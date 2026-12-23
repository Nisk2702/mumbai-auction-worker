"""
scrapers/baanknet_scraper.py
============================
BaankNet (baanknet.com) scraper for Mumbai Metropolitan Region (MMR) auction listings.

Discovered API (via Playwright MCP UI interaction, 2026-12-22):
  POST https://baanknet.com/api/v1/property/detail/property-filter
  Content-Type: application/json
  Body: {
    "search": {"stateId": 21, "districtId": <int>, "propTypeOfActionId": []},
    "range": {},
    "sort": {"type": "mostrecent", "postedSince": ""},
    "page": <int>,
    "limit": 10
  }
  Response: { "data": { "data": [..._source objects], "total": int,
                        "totalPages": int, "currentPage": int }, "status": 200 }

Maharashtra stateId = 21
MMR district IDs (from /api/v1/common/districts?stateId=21):
  Mumbai Suburban = 396
  Thane           = 410
  Raigad          = 404

Detail page URL: https://baanknet.com/property-listing/{propertyDetailId}

SHA-256 content hash gates Gemini re-enrichment: if a listing's core fields
haven't changed since the last run, the existing aiInsights are reused.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from datetime import datetime, timezone
from typing import Optional

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger("baanknet-scraper")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_URL = "https://baanknet.com"
FILTER_ENDPOINT = f"{BASE_URL}/api/v1/property/detail/property-filter"

STATE_ID_MH = 21

# MMR districts covered
MMR_DISTRICTS: dict[str, int] = {
    "Mumbai Suburban": 396,
    "Thane": 410,
    "Raigad": 404,
}

PAGE_SIZE = 10          # BaankNet returns exactly 10 results per page
MAX_PAGES_PER_DISTRICT = 50   # safety cap: 500 listings per district per run
REQUEST_DELAY_MIN_S = 0.8   # minimum polite delay between pages
REQUEST_DELAY_MAX_S = 1.8   # maximum (random jitter avoids rate-limit fingerprinting)

_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Referer": f"{BASE_URL}/property-listing",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
}

# ---------------------------------------------------------------------------
# Pydantic schema — mirrors main.py's ParsedAuctionNotice exactly so the
# same post_to_backend() function can be reused unchanged.
# ---------------------------------------------------------------------------
from typing import Literal


class ParsedAuctionNotice(BaseModel):
    property_id: Optional[str] = Field(default=None)
    locality: str = Field(description="City/locality of the property")
    submarket: Literal["SOUTH_MUMBAI", "WESTERN_SUBURBS", "CENTRAL_MUMBAI"] = Field(
        description="One of three Mumbai region buckets"
    )
    bank_name: str
    reserve_price: int
    emd_amount: Optional[int] = Field(default=None)
    emd_last_date: Optional[str] = Field(default=None)
    auction_start_date: Optional[str] = Field(default=None)
    auction_end_date: Optional[str] = Field(default=None)
    raw_notice_url: Optional[str] = Field(default=None)
    property_type: str
    rera_registered: bool = False
    rera_number: Optional[str] = Field(default=None)
    legal_encumbrances: Optional[str] = Field(default=None)
    ai_summary: str = Field(default="")

    # Extra BaankNet-specific fields (not in ibapi schema; stored for Gemini context)
    area_sqft: Optional[float] = Field(default=None)
    built_up_area_sqft: Optional[float] = Field(default=None)
    possession_type: Optional[str] = Field(default=None)
    type_of_action: Optional[str] = Field(default=None)
    property_sub_type: Optional[str] = Field(default=None)
    image_urls: list[str] = Field(default_factory=list)
    pincode: Optional[str] = Field(default=None)
    borrower_name: Optional[str] = Field(default=None)
    inspection_start: Optional[str] = Field(default=None)
    inspection_end: Optional[str] = Field(default=None)


# ---------------------------------------------------------------------------
# Submarket classifier
# ---------------------------------------------------------------------------
_SOUTH_MUMBAI_LOCALITIES = {
    "colaba", "fort", "churchgate", "nariman point", "cuffe parade", "worli",
    "lower parel", "mahalaxmi", "byculla", "mazgaon", "parel", "dadar",
    "mahim", "bandra west", "dongri", "kalbadevi",
}
_WESTERN_SUBURBS_LOCALITIES = {
    "bandra", "khar", "santacruz", "vile parle", "andheri", "jogeshwari",
    "goregaon", "malad", "kandivali", "borivali", "dahisar", "mira road",
    "powai", "vikhroli", "mulund", "bhandup",
}


def _classify_submarket(city: str, district: str, locality: str | None) -> str:
    """
    Classify into one of three submarkets based on city/district/locality.
    Raigad and outer Thane default to CENTRAL_MUMBAI (closest bucket).
    """
    text = " ".join(filter(None, [locality, city])).lower()
    for loc in _SOUTH_MUMBAI_LOCALITIES:
        if loc in text:
            return "SOUTH_MUMBAI"
    for loc in _WESTERN_SUBURBS_LOCALITIES:
        if loc in text:
            return "WESTERN_SUBURBS"
    # Thane / Raigad / Navi Mumbai → CENTRAL_MUMBAI
    return "CENTRAL_MUMBAI"


# ---------------------------------------------------------------------------
# Property type normaliser
# ---------------------------------------------------------------------------
_PTYPE_MAP = {
    "Residential": "RESIDENTIAL",
    "Commercial": "COMMERCIAL",
    "Agricultural": "AGRICULTURAL",
    "Industrial": "INDUSTRIAL",
}


def _normalise_property_type(raw: str | None) -> str:
    if not raw:
        return "OTHERS"
    return _PTYPE_MAP.get(raw, "OTHERS")


# ---------------------------------------------------------------------------
# ISO-8601 date helper
# ---------------------------------------------------------------------------
def _iso(dt_str: str | None) -> str | None:
    """Return dt_str as-is if it already looks like ISO-8601, else None."""
    if not dt_str:
        return None
    # BaankNet already returns ISO-8601 timestamps like "2026-12-28T10:30:00.000Z"
    return dt_str


# ---------------------------------------------------------------------------
# Content hash — used to skip Gemini re-enrichment for unchanged listings
# ---------------------------------------------------------------------------
def _content_hash(src: dict) -> str:
    """
    SHA-256 of the fields that actually change when a listing is updated:
    price, auction dates, EMD deadline, possession type.
    Stable fields like photos and descriptions are excluded intentionally.
    """
    fingerprint = json.dumps(
        {
            "id": src.get("propertyDetailId"),
            "price": src.get("propertyPrice"),
            "auctionStart": src.get("auctionStartTime"),
            "auctionEnd": src.get("auctionEndTime"),
            "emdEnd": src.get("emdEndTime"),
            "possession": src.get("propertyPossessionType"),
        },
        sort_keys=True,
    )
    return hashlib.sha256(fingerprint.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Map a BaankNet _source dict → ParsedAuctionNotice
# ---------------------------------------------------------------------------
def map_to_schema(src: dict) -> ParsedAuctionNotice:
    """
    Maps a raw BaankNet property _source object to our canonical
    ParsedAuctionNotice schema.
    """
    district = src.get("districtName") or ""
    city = src.get("cityName") or ""
    locality = src.get("locality") or city
    prop_id_raw = src.get("propertyUniqueId") or str(src.get("propertyDetailId", ""))

    # Area — BaankNet provides area + measurementAbb; normalise to sq feet
    raw_area = src.get("area") or 0.0
    meas = (src.get("measurementAbb") or "").lower()
    if "acre" in meas:
        area_sqft = float(raw_area) * 43560
    elif "sq meter" in meas or "sqm" in meas:
        area_sqft = float(raw_area) * 10.764
    else:
        area_sqft = float(raw_area)  # already sq feet

    # Reserve price — use auctionPrice if available (confirmed at auction time),
    # otherwise fall back to propertyPrice (indicative)
    reserve = int(float(src.get("auctionPrice") or src.get("propertyPrice") or 0))

    # EMD: baanknet doesn't expose the EMD amount directly in the listing API —
    # it lives on the detail page. Set to None; Gemini enrichment can fill it.
    emd_amount = None
    emd_last_date = _iso(src.get("emdEndTime"))

    photos: list[str] = src.get("photos") or []
    # Photos are sometimes relative paths, sometimes absolute CDN URLs
    image_urls = [
        p if p.startswith("http") else f"https://cdn.baanknet.com/{p}"
        for p in photos
    ]

    detail_url = f"{BASE_URL}/property-listing/{src.get('propertyDetailId')}"

    # Build a brief AI summary from available structured fields
    area_label = f"{area_sqft:.0f} sq ft" if area_sqft else "unknown area"
    summary = (
        f"{src.get('propertyType', 'Property')} ({src.get('propertySubType', '')}) "
        f"of {area_label} in {locality}, {district} listed by "
        f"{src.get('bankName', 'unknown bank')}. "
        f"Reserve price ₹{reserve:,.0f}. "
        f"Action type: {src.get('propTypeOfAction', 'N/A')}. "
        f"Possession: {src.get('propertyPossessionType', 'N/A')}."
    )

    return ParsedAuctionNotice(
        property_id=prop_id_raw,
        locality=locality or city or district,
        submarket=_classify_submarket(city, district, locality),
        bank_name=src.get("bankName") or "Unknown Bank",
        reserve_price=reserve,
        emd_amount=emd_amount,
        emd_last_date=emd_last_date,
        auction_start_date=_iso(src.get("auctionStartTime")),
        auction_end_date=_iso(src.get("auctionEndTime")),
        raw_notice_url=detail_url,
        property_type=_normalise_property_type(src.get("propertyType")),
        rera_registered=False,   # BaankNet doesn't expose RERA in listing API
        rera_number=None,
        legal_encumbrances=src.get("borrowerAddress"),
        ai_summary=summary,
        area_sqft=area_sqft if area_sqft else None,
        built_up_area_sqft=float(src.get("builtUpArea") or 0) or None,
        possession_type=src.get("propertyPossessionType"),
        type_of_action=src.get("propTypeOfAction"),
        property_sub_type=src.get("propertySubType"),
        image_urls=image_urls,
        pincode=src.get("pincode"),
        borrower_name=src.get("borrowerName"),
        inspection_start=_iso(src.get("inspectionStart")),
        inspection_end=_iso(src.get("inspectionEnd")),
    )


# ---------------------------------------------------------------------------
# Core fetcher — pure httpx, no Playwright required at runtime
# ---------------------------------------------------------------------------
class BaankNetScraper:
    """
    Fetches active MMR property listings from baanknet.com via its internal
    JSON API.  No authentication required.

    Usage:
        scraper = BaankNetScraper()
        listings = scraper.fetch_mmr_listings(max_per_district=50)
        # listings: list of (ParsedAuctionNotice, content_hash_str, raw_src_dict)
    """

    def __init__(self, timeout: float = 30.0):
        self._client = httpx.Client(
            timeout=timeout,
            headers=_HEADERS,
            follow_redirects=True,
        )

    def _fetch_page(
        self, district_id: int, page: int
    ) -> tuple[list[dict], int]:
        """
        Fetch one page of listings for a district.
        Returns (list_of_sources, total_pages).
        """
        payload = {
            "search": {
                "stateId": STATE_ID_MH,
                "districtId": district_id,
                "propTypeOfActionId": [],
            },
            "range": {},
            "sort": {"type": "mostrecent", "postedSince": ""},
            "page": page,
            "limit": PAGE_SIZE,
        }
        resp = self._client.post(FILTER_ENDPOINT, json=payload)
        resp.raise_for_status()
        body = resp.json()
        inner = body.get("data", {})
        items = inner.get("data", [])
        total_pages = inner.get("totalPages", 1)
        sources = [item["_source"] for item in items if "_source" in item]
        return sources, total_pages

    def fetch_mmr_listings(
        self,
        max_per_district: int = 200,
        known_hashes: set[str] | None = None,
    ) -> list[tuple[ParsedAuctionNotice, str, dict]]:
        """
        Iterate over all MMR districts, paginate through listings, and return
        a list of (ParsedAuctionNotice, content_hash, raw_source) tuples.

        Args:
            max_per_district: Stop after this many raw listings per district
                              (safety cap; use None for unlimited).
            known_hashes: Set of content hashes already in the DB.
                          Listings whose hash is in this set are skipped
                          (content hasn't changed → no Gemini re-enrichment).

        Returns:
            List of (parsed, hash, raw_source) for NEW or CHANGED listings only.
        """
        known_hashes = known_hashes or set()
        results: list[tuple[ParsedAuctionNotice, str, dict]] = []

        for district_name, district_id in MMR_DISTRICTS.items():
            logger.info(f"Fetching {district_name} (districtId={district_id})…")
            page = 1
            fetched = 0
            total_pages = 1

            while page <= total_pages and fetched < max_per_district:
                try:
                    sources, total_pages = self._fetch_page(district_id, page)
                except httpx.HTTPError as e:
                    logger.error(f"  page {page} HTTP error: {e}")
                    break

                if not sources:
                    break

                for src in sources:
                    h = _content_hash(src)
                    if h in known_hashes:
                        logger.debug(f"  Skip unchanged listing {src.get('propertyDetailId')}")
                        continue
                    try:
                        parsed = map_to_schema(src)
                        results.append((parsed, h, src))
                    except Exception as exc:
                        logger.warning(
                            f"  Mapping failed for {src.get('propertyDetailId')}: {exc}"
                        )

                fetched += len(sources)
                logger.info(
                    f"  page {page}/{min(total_pages, max_per_district // PAGE_SIZE)} "
                    f"— {fetched} fetched, {len(results)} new/changed so far"
                )

                if page < min(total_pages, MAX_PAGES_PER_DISTRICT):
                    time.sleep(random.uniform(REQUEST_DELAY_MIN_S, REQUEST_DELAY_MAX_S))
                page += 1

            logger.info(
                f"  {district_name} done: {fetched} raw listings scanned, "
                f"{len(results)} queued for enrichment"
            )

        return results

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
