"""
scrapers/baanknet_scraper.py
============================
BaankNet (baanknet.com) scraper for Mumbai Metropolitan Region (MMR).

API discovered via Playwright MCP (2026-12-22):
  POST https://baanknet.com/api/v1/property/detail/property-filter
  Body: { "search": {"stateId": 21, "districtId": <int>, "propTypeOfActionId": []},
          "range": {}, "sort": {"type": "mostrecent", "postedSince": ""},
          "page": <int>, "limit": 10 }
  Response: { "data": { "data": [...], "total", "totalPages", "currentPage" } }

District IDs  — Mumbai Suburban=396, Thane=410, Raigad=404
Detail URL    — https://baanknet.com/property-detail/{id}/{sha1("/property-detail/{id}")}
                (see detail_page_url)
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from typing import Literal, Optional

import httpx
from pydantic import BaseModel, Field

from scrapers.mmr_classifier import (
    classify_submarket,
    normalize_locality,
    SOUTH_MUMBAI, WESTERN_SUBURBS, CENTRAL_SUBURBS,
    HARBOUR_NAVI_MUMBAI, THANE_DISTRICT, EXTENDED_MMR, UNKNOWN,
)

logger = logging.getLogger("baanknet-scraper")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_URL         = "https://baanknet.com"
FILTER_ENDPOINT  = f"{BASE_URL}/api/v1/property/detail/property-filter"
STATE_ID_MH      = 21

MMR_DISTRICTS: dict[str, int] = {
    "Mumbai Suburban": 396,
    "Thane":           410,
    "Raigad":          404,
}

PAGE_SIZE              = 10
# Hard cap per district. Mumbai Suburban alone had 1,030 listings (103 pages)
# in Dec 2026, so the cap must sit well above that: a district that hits the
# cap is reported as incomplete and blocks the stale-listing sweep.
MAX_PAGES_PER_DISTRICT = 300
REQUEST_DELAY_MIN_S    = 0.8
REQUEST_DELAY_MAX_S    = 1.8

_HEADERS = {
    "Content-Type": "application/json",
    "Accept":       "application/json, text/javascript, */*; q=0.01",
    "Referer":      f"{BASE_URL}/property-listing",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
}

# ---------------------------------------------------------------------------
# Submarket Literal — now 7 zones + UNKNOWN (expanded from 3)
# ---------------------------------------------------------------------------
SubmarketType = Literal[
    "SOUTH_MUMBAI",
    "WESTERN_SUBURBS",
    "CENTRAL_SUBURBS",
    "HARBOUR_NAVI_MUMBAI",
    "THANE_DISTRICT",
    "EXTENDED_MMR",
    "UNKNOWN",
]

# ---------------------------------------------------------------------------
# RERA 3-state enum
# ---------------------------------------------------------------------------
ReraStatus = Literal["REGISTERED", "NOT_FOUND_IN_NOTICE", "PARSE_FAILED"]

# ---------------------------------------------------------------------------
# Pydantic schema
# ---------------------------------------------------------------------------
class ParsedAuctionNotice(BaseModel):
    property_id:          Optional[str]  = Field(default=None)
    locality:             str            = Field(description="Normalised title-case locality name")
    submarket:            SubmarketType  = Field(description="7-zone MMR submarket")
    bank_name:            str
    reserve_price:        int
    emd_amount:           Optional[int]  = Field(default=None)
    emd_last_date:        Optional[str]  = Field(default=None)
    auction_start_date:   Optional[str]  = Field(default=None)
    auction_end_date:     Optional[str]  = Field(default=None)
    raw_notice_url:       Optional[str]  = Field(default=None)
    property_type:        str
    # 3-state RERA
    rera_status:          ReraStatus     = Field(default="NOT_FOUND_IN_NOTICE")
    rera_number:          Optional[str]  = Field(default=None)
    legal_encumbrances:   Optional[str]  = Field(default=None)
    ai_summary:           str            = Field(default="")
    enrichment_status:    str            = Field(default="PENDING")  # PENDING | OK | FAILED

    # BaankNet-specific enrichment fields
    area_sqft:            Optional[float] = Field(default=None)
    built_up_area_sqft:   Optional[float] = Field(default=None)
    possession_type:      Optional[str]   = Field(default=None)
    type_of_action:       Optional[str]   = Field(default=None)
    property_sub_type:    Optional[str]   = Field(default=None)
    image_urls:           list[str]       = Field(default_factory=list)
    pincode:              Optional[str]   = Field(default=None)
    borrower_name:        Optional[str]   = Field(default=None)
    inspection_start:     Optional[str]   = Field(default=None)
    inspection_end:       Optional[str]   = Field(default=None)
    district:             Optional[str]   = Field(default=None)

    # Data-quality signals
    discount_pct:         Optional[float] = Field(default=None)   # NULL when confidence is low
    discount_confidence:  str             = Field(default="NONE")  # NONE | LOW | MEDIUM | HIGH


# ---------------------------------------------------------------------------
# Property type normaliser
# ---------------------------------------------------------------------------
_PTYPE_MAP = {
    "Residential": "RESIDENTIAL",
    "Commercial":  "COMMERCIAL",
    "Agricultural":"AGRICULTURAL",
    "Industrial":  "INDUSTRIAL",
}

def _normalise_property_type(raw: str | None) -> str:
    if not raw:
        return "OTHERS"
    return _PTYPE_MAP.get(raw, "OTHERS")


# ---------------------------------------------------------------------------
# Canonical content hash
# Only canonicalized material fields; volatile ones (timestamps, view counts)
# are excluded so a listing doesn't re-trigger enrichment on every run.
# ---------------------------------------------------------------------------
def content_hash(src: dict) -> str:
    """
    SHA-256 over the fields that signal a real data change:
    notice text, address, reserve price, property type, area, bank, auction date.
    """
    fingerprint = json.dumps(
        {
            "id":           src.get("propertyUniqueId") or src.get("propertyDetailId"),
            "reserve":      src.get("auctionPrice") or src.get("propertyPrice"),
            "bank":         src.get("bankName"),
            "propertyType": src.get("propertyType"),
            "area":         src.get("area"),
            "auctionStart": src.get("auctionStartTime"),
            "address":      src.get("borrowerAddress"),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(fingerprint.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Public detail-page link
# BaankNet's own frontend (getSecuredUrl / secureWindowOpen) builds the link as
#   /property-detail/{id}/{sha1_hex("/property-detail/{id}")}
# Without the SHA-1 segment the page loads without the property details.
# ---------------------------------------------------------------------------
def detail_page_url(property_detail_id) -> Optional[str]:
    if property_detail_id in (None, ""):
        return None
    path = f"/property-detail/{property_detail_id}"
    token = hashlib.sha1(path.encode()).hexdigest()
    return f"{BASE_URL}{path}/{token}"


# ---------------------------------------------------------------------------
# ISO-8601 passthrough
# ---------------------------------------------------------------------------
def _iso(dt_str: str | None) -> str | None:
    return dt_str if dt_str else None


# ---------------------------------------------------------------------------
# Area → sq ft normaliser
# ---------------------------------------------------------------------------
def _area_sqft(src: dict) -> Optional[float]:
    raw = src.get("area")
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if val <= 0:
        return None
    meas = (src.get("measurementAbb") or "").lower()
    if "acre" in meas:
        return round(val * 43560, 2)
    if "sq meter" in meas or "sqm" in meas:
        return round(val * 10.764, 2)
    return round(val, 2)   # already sq feet


# ---------------------------------------------------------------------------
# Discount calculation with confidence gating
# Returns (discount_pct | None, confidence_label)
#
# Extreme discounts (< -50% or > 90%) indicate a bad benchmark match —
# store NULL instead of a bogus number.
# ---------------------------------------------------------------------------
_MARKET_RATES: dict[str, float] = {
    "bandra west": 55000, "bandra east": 34000, "bandra": 42000,
    "worli": 62000, "lower parel": 45000, "parel": 38000,
    "andheri east": 24500, "andheri west": 27500, "andheri": 26000,
    "powai": 26500, "juhu": 52000, "santacruz": 30000,
    "goregaon east": 21000, "goregaon west": 20000, "goregaon": 20500,
    "malad west": 19500, "malad east": 18500, "malad": 19000,
    "kandivali": 18000, "borivali": 17500, "dahisar": 15500,
    "mira road": 12500, "chembur": 22500, "mulund": 18000,
    "vikhroli": 17000, "ghatkopar": 19500, "kurla": 18000,
    "thane west": 15000, "thane east": 13500, "thane": 14000,
    "kalyan": 9500, "dombivli": 8500, "ulhasnagar": 7000,
    "bhiwandi": 6000, "badlapur": 6500, "ambernath": 7500,
    "vashi": 20000, "nerul": 18000, "kharghar": 14000,
    "panvel": 10000, "new panvel": 10500, "belapur": 17000,
    "navi mumbai": 15000, "neral": 4000, "khopoli": 3500,
    "karjat": 3000, "alibaug": 8000, "pen": 4500,
    "mahad": 4000, "matheran": 6000,
}
_DISCOUNT_LOW_THRESHOLD  = -50.0
_DISCOUNT_HIGH_THRESHOLD  = 90.0
_DISCOUNT_WARN_ABS        = 80.0      # log a data-quality warning above this
_MIN_PLAUSIBLE_RESERVE    = 100_000   # Rs 1 lakh
_MIN_PLAUSIBLE_AREA_SQFT  = 100.0

def _compute_discount(
    locality: str,
    reserve_price: int,
    area_sqft: Optional[float],
    property_type: str,
) -> tuple[Optional[float], str]:
    """
    Returns (discount_pct, confidence).
    discount_pct is None when confidence is NONE or LOW.
    """
    # No benchmark possible without area
    if not area_sqft or area_sqft <= 0:
        return None, "NONE"

    # Implausible source data (seen live: reserve = Rs 0 / Rs 1, area = 1-71 sq ft
    # on flats). A benchmark built on these is meaningless.
    if reserve_price < _MIN_PLAUSIBLE_RESERVE or area_sqft < _MIN_PLAUSIBLE_AREA_SQFT:
        logger.warning(
            f"Implausible inputs for discount: {locality} reserve=₹{reserve_price:,} "
            f"area={area_sqft}sqft → discount_pct=NULL"
        )
        return None, "LOW"

    # Agricultural / industrial have poor per-sqft comps
    if property_type in ("AGRICULTURAL", "INDUSTRIAL", "OTHERS"):
        return None, "NONE"

    locality_key = locality.lower().strip()
    rate = None
    # longest-match lookup
    best_len = 0
    for key, r in _MARKET_RATES.items():
        if key in locality_key and len(key) > best_len:
            best_len = len(key)
            rate = r

    if rate is None:
        return None, "NONE"

    market_value = rate * area_sqft
    if market_value <= 0:
        return None, "NONE"

    pct = round((market_value - reserve_price) / market_value * 100, 2)

    if abs(pct) > _DISCOUNT_WARN_ABS:
        logger.warning(
            f"DATA-QUALITY: |discount| > {_DISCOUNT_WARN_ABS:.0f}% for {locality}: "
            f"{pct:.1f}% (reserve=₹{reserve_price:,}, area={area_sqft}sqft)"
        )

    # Guardrail: extreme values → low confidence, store NULL
    if pct < _DISCOUNT_LOW_THRESHOLD or pct > _DISCOUNT_HIGH_THRESHOLD:
        logger.warning(
            f"Discount guardrail: {locality} reserve=₹{reserve_price:,} "
            f"area={area_sqft}sqft rate={rate} → {pct:.1f}% (storing NULL)"
        )
        return None, "LOW"

    confidence = "HIGH" if best_len >= 8 else "MEDIUM"
    return pct, confidence


# ---------------------------------------------------------------------------
# Map BaankNet _source → ParsedAuctionNotice
# ---------------------------------------------------------------------------
def map_to_schema(src: dict) -> ParsedAuctionNotice:
    district_raw = src.get("districtName") or ""
    city_raw     = src.get("cityName") or ""
    locality_raw = src.get("locality") or city_raw

    # Normalise locality: title-case, clean whitespace
    locality = normalize_locality(locality_raw) or normalize_locality(city_raw) or normalize_locality(district_raw)

    prop_id = src.get("propertyUniqueId") or str(src.get("propertyDetailId", ""))

    area = _area_sqft(src)
    reserve = int(float(src.get("auctionPrice") or src.get("propertyPrice") or 0))
    prop_type = _normalise_property_type(src.get("propertyType"))

    # Submarket: deterministic classifier (PIN → keyword → district → UNKNOWN)
    pincode = (src.get("pincode") or "").strip() or None
    submarket = classify_submarket(locality_raw, city_raw, district_raw, pincode)

    # Discount (guardrailed)
    discount_pct, discount_confidence = _compute_discount(
        locality, reserve, area, prop_type
    )

    photos = src.get("photos") or []
    image_urls = [
        p if p.startswith("http") else f"https://cdn.baanknet.com/{p}"
        for p in photos
    ]

    detail_url = detail_page_url(src.get("propertyDetailId"))

    summary = (
        f"{src.get('propertyType', 'Property')} ({src.get('propertySubType', '') or ''}) "
        f"of {f'{area:.0f} sq ft' if area else 'unknown area'} in {locality}, {district_raw} "
        f"listed by {src.get('bankName', 'unknown bank')}. "
        f"Reserve ₹{reserve:,.0f}. "
        f"Action: {src.get('propTypeOfAction', 'N/A')}. "
        f"Possession: {src.get('propertyPossessionType', 'N/A')}."
    )

    return ParsedAuctionNotice(
        property_id         = prop_id,
        locality            = locality or district_raw,
        submarket           = submarket,
        bank_name           = src.get("bankName") or "Unknown Bank",
        reserve_price       = reserve,
        emd_amount          = None,   # not in listing API
        emd_last_date       = _iso(src.get("emdEndTime")),
        auction_start_date  = _iso(src.get("auctionStartTime")),
        auction_end_date    = _iso(src.get("auctionEndTime")),
        raw_notice_url      = detail_url,
        property_type       = prop_type,
        rera_status         = "NOT_FOUND_IN_NOTICE",   # BaankNet listing API has no RERA field
        rera_number         = None,
        # BaankNet's listing API has no encumbrance field. borrowerAddress is an
        # address (often the borrower's office, not the property), and storing it
        # here made the risk score flag every listing as legally encumbered.
        # The raw address stays in raw_payload.
        legal_encumbrances  = None,
        ai_summary          = summary,
        enrichment_status   = "PENDING",
        area_sqft           = area,
        built_up_area_sqft  = float(src.get("builtUpArea") or 0) or None,
        possession_type     = src.get("propertyPossessionType"),
        type_of_action      = src.get("propTypeOfAction"),
        property_sub_type   = src.get("propertySubType"),
        image_urls          = image_urls,
        pincode             = pincode,
        borrower_name       = src.get("borrowerName"),
        inspection_start    = _iso(src.get("inspectionStart")),
        inspection_end      = _iso(src.get("inspectionEnd")),
        district            = district_raw or None,
        discount_pct        = discount_pct,
        discount_confidence = discount_confidence,
    )


# ---------------------------------------------------------------------------
# BaankNet scraper
# ---------------------------------------------------------------------------
class BaankNetScraper:
    """
    Fetches active MMR property listings via BaankNet's internal JSON API.
    No authentication required.

    Returns:
        list of (ParsedAuctionNotice, content_hash_hex, raw_source_dict)
        Only listings whose content hash is NOT in known_hashes are returned.
    """

    def __init__(self, timeout: float = 30.0):
        self._client = httpx.Client(
            timeout=timeout,
            headers=_HEADERS,
            follow_redirects=True,
        )
        self.last_scan: dict = {}

    def _fetch_page(self, district_id: int, page: int) -> tuple[list[dict], int]:
        payload = {
            "search": {
                "stateId":          STATE_ID_MH,
                "districtId":       district_id,
                "propTypeOfActionId": [],
            },
            "range":  {},
            "sort":   {"type": "mostrecent", "postedSince": ""},
            "page":   page,
            "limit":  PAGE_SIZE,
        }
        resp = self._client.post(FILTER_ENDPOINT, json=payload)
        resp.raise_for_status()
        body  = resp.json()
        inner = body.get("data", {})
        items = inner.get("data", [])
        total_pages = inner.get("totalPages", 1)
        sources = [item["_source"] for item in items if "_source" in item]
        return sources, total_pages

    def fetch_mmr_listings(
        self,
        max_per_district: int | None = None,
        known_hashes: set[str] | None = None,
    ) -> list[tuple[ParsedAuctionNotice, str, dict]]:
        """
        Returns (parsed, content_hash, raw_source) for NEW or CHANGED listings only.
        Listings whose hash is in known_hashes are skipped (no Gemini call).

        Scan statistics for the run are left in self.last_scan:
          scanned   - every listing seen, changed or not
          seen_ids  - source property IDs of every listing seen
          complete  - True only if every district was paginated to its last page
          per_district - {name: {"scanned", "total_pages", "complete"}}
        The stale-listing sweep must only use seen_ids when complete is True.

        max_per_district=None scans each district fully (up to
        MAX_PAGES_PER_DISTRICT). Any smaller cap makes the scan incomplete.
        """
        known_hashes = known_hashes or set()
        results: list[tuple[ParsedAuctionNotice, str, dict]] = []
        seen_ids: list[str] = []
        unchanged = 0
        per_district: dict[str, dict] = {}

        for district_name, district_id in MMR_DISTRICTS.items():
            logger.info(f"Fetching {district_name} (districtId={district_id})…")
            page = 1
            fetched = 0
            total_pages = 1
            complete = False

            while True:
                if max_per_district is not None and fetched >= max_per_district:
                    break
                if page > MAX_PAGES_PER_DISTRICT:
                    logger.warning(f"  {district_name}: hit MAX_PAGES_PER_DISTRICT={MAX_PAGES_PER_DISTRICT}")
                    break
                try:
                    sources, total_pages = self._fetch_page(district_id, page)
                except (httpx.HTTPError, ValueError) as e:
                    logger.error(f"  page {page} error: {e}")
                    break

                if not sources:
                    complete = True   # ran past the last page
                    break

                for src in sources:
                    sid = src.get("propertyUniqueId") or str(src.get("propertyDetailId", ""))
                    if sid:
                        seen_ids.append(sid)
                    h = content_hash(src)
                    if h in known_hashes:
                        unchanged += 1
                        continue
                    try:
                        parsed = map_to_schema(src)
                        results.append((parsed, h, src))
                    except Exception as exc:
                        logger.warning(f"  Mapping failed for {src.get('propertyDetailId')}: {exc}")

                fetched += len(sources)
                if page % 10 == 0 or page >= total_pages:
                    logger.info(f"  page {page}/{total_pages} — {fetched} scanned, "
                                f"{len(results)} new/changed so far")
                if page >= total_pages:
                    complete = True
                    break
                time.sleep(random.uniform(REQUEST_DELAY_MIN_S, REQUEST_DELAY_MAX_S))
                page += 1

            per_district[district_name] = {
                "scanned": fetched, "total_pages": total_pages, "complete": complete,
            }
            logger.info(f"  {district_name} done: {fetched} scanned, "
                        f"complete={complete}, {len(results)} queued so far")

        self.last_scan = {
            "scanned": len(seen_ids),
            "seen_ids": seen_ids,
            "unchanged": unchanged,
            "complete": all(d["complete"] for d in per_district.values()),
            "per_district": per_district,
        }
        return results

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
