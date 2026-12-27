"""
main.py
=================================================================
Render Cron Job worker for the Mumbai Auction Aggregator SaaS.

Designed to run ONCE per invocation (Render Cron Jobs spin up a fresh
container, run the command, and tear it down) — not as a long-running
daemon. Exits with a non-zero status code on failure so Render's cron
monitoring/alerting can flag failed runs.

Pipeline:
    1. Load config strictly from environment variables (fail fast if missing).
    2. Ingest a raw, messy bank auction notice (mocked here; swap for a
       real scraper/email-parser upstream).
    3. Parse it into a strict schema via OpenAI structured outputs (Pydantic).
    4. Compute AI insights (risk index + valuation gap) against a mock
       Mumbai market price-per-sqft dictionary.
    5. POST the structured payload to the Java Spring Boot backend running
       on Render, authenticated via a shared X-Internal-Secret header.

Render Cron Job setup:
    Build Command:  pip install -r requirements.txt
    Start Command:  python main.py
    Schedule:       e.g. "0 */6 * * *"  (every 6 hours)
    Env vars:       OPENAI_API_KEY, SPRING_BACKEND_URL, INTERNAL_AUTH_SECRET
=================================================================
"""

import os
import sys
import json
import logging
from datetime import datetime, timezone
from typing import Optional, Literal

import httpx
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from dotenv import load_dotenv
load_dotenv()
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ---------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("mumbai-auctions-worker")


# ---------------------------------------------------------------
# CONFIGURATION — loaded strictly from environment variables.
# Set these in the Render Cron Job's "Environment" tab.
# ---------------------------------------------------------------
def load_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        logger.error(f"Missing required environment variable: {name}")
        sys.exit(1)
    return value


GEMINI_API_KEY = load_required_env("GEMINI_API_KEY")
SPRING_BACKEND_URL = load_required_env("SPRING_BACKEND_URL")
INTERNAL_AUTH_SECRET = load_required_env("INTERNAL_AUTH_SECRET")

INGEST_ENDPOINT = f"{SPRING_BACKEND_URL.rstrip('/')}/api/v1/internal/auctions"

client = genai.Client(api_key=GEMINI_API_KEY)


IBAPI_URL = "https://ibapi.in/sale_info_home.aspx"


# ---------------------------------------------------------------
# 1. IBAPI.IN SCRAPER — Playwright drives the ASP.NET form
# ---------------------------------------------------------------
def fetch_auction_notices(max_listings: int = 10) -> list[dict]:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1280, "height": 800},
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = context.new_page()

        page.goto("https://ibapi.in", wait_until="load", timeout=60000)
        page.wait_for_timeout(2000)
        page.evaluate("document.getElementById('form_search').submit()")
        page.wait_for_url("**/sale_info_home.aspx", timeout=30000)
        page.wait_for_load_state("load")
        page.wait_for_timeout(2000)

        state_dd = page.locator("#DropDownList_State").first
        state_dd.wait_for(state="visible", timeout=15000)
        with page.expect_response(lambda r: r.request.method == "POST"):
            state_dd.select_option(label="MAHARASHTRA")
        page.wait_for_timeout(2000)

        page.wait_for_function("document.querySelector('#DropDownList_District').options.length > 1", timeout=15000)
        with page.expect_response(lambda r: r.request.method == "POST"):
            page.locator("#DropDownList_District").select_option(label="MUMBAI")
        page.wait_for_timeout(2000)

        page.locator("#chk_term").check()
        page.wait_for_timeout(500)
        page.locator("#Button_search").click()
        page.wait_for_selector("table, .table-responsive", timeout=20000)
        page.wait_for_timeout(2000)

        data_rows = page.locator("table").nth(6).locator("tr").all()
        logger.info(f"Fetched {len(data_rows) - 1} listings from ibapi.in")

        listings = []
        for row in data_rows[1:max_listings + 1]:
            cells = [td.inner_text().strip() for td in row.locator("td").all()]
            if len(cells) < 5:
                continue
            text = (
                f"Property ID: {cells[0]}\n"
                f"Bank Name: {cells[1]}\n"
                f"Property Type: {cells[2]}\n"
                f"Reserve Price (Rs): {cells[3]}\n"
                f"EMD (Rs): {cells[4]}\n"
                f"EMD Last Date: {cells[5] if len(cells) > 5 else ''}\n"
                f"Auction Start Date: {cells[6] if len(cells) > 6 else ''}\n"
                f"Auction End Date: {cells[7] if len(cells) > 7 else ''}\n"
                f"State: {cells[8] if len(cells) > 8 else ''}\n"
                f"District: {cells[9] if len(cells) > 9 else ''}\n"
                f"City: {cells[10] if len(cells) > 10 else ''}\n"
            )
            link = row.locator("a").first
            href = link.get_attribute("href") if link.count() > 0 else None
            url = ("https://ibapi.in/" + href.lstrip("./")) if href else IBAPI_URL
            listings.append({"raw_text": text, "source_url": url})

        browser.close()
    return listings


def listing_to_text(listing: dict) -> tuple[str, str]:
    return listing["raw_text"], listing["source_url"]


# ---------------------------------------------------------------
# 2. STRICT PYDANTIC SCHEMA — Gemini enrichment target for ibapi notices
#    (BaankNet uses scrapers/baanknet_scraper.py's own schema)
# ---------------------------------------------------------------
class ParsedAuctionNotice(BaseModel):
    property_id: Optional[str] = Field(default=None, description="Unique property ID e.g. BARB00622020004")
    locality: str = Field(description="Title-cased city/locality e.g. 'Kandivali East'")
    submarket: Literal[
        "SOUTH_MUMBAI", "WESTERN_SUBURBS", "CENTRAL_SUBURBS",
        "HARBOUR_NAVI_MUMBAI", "THANE_DISTRICT", "EXTENDED_MMR", "UNKNOWN"
    ] = Field(
        description=(
            "7-zone MMR classification. "
            "SOUTH_MUMBAI=Island City south of Sion; "
            "WESTERN_SUBURBS=Bandra→Borivali/Mira Road; "
            "CENTRAL_SUBURBS=Sion/Kurla/Chembur/Mulund; "
            "HARBOUR_NAVI_MUMBAI=Vashi/Nerul/Panvel/Navi Mumbai; "
            "THANE_DISTRICT=Thane city+Kalyan-Dombivli+Bhiwandi; "
            "EXTENDED_MMR=Raigad/Karjat/Khopoli/Neral/Mahad; "
            "UNKNOWN=cannot classify reliably."
        )
    )
    bank_name: str = Field(description="Name of the bank e.g. 'BANK OF BARODA'")
    reserve_price: int = Field(description="Reserve price in whole INR rupees, numeric only")
    emd_amount: Optional[int] = Field(default=None)
    emd_last_date: Optional[str] = Field(default=None, description="ISO-8601")
    auction_start_date: Optional[str] = Field(default=None, description="ISO-8601")
    auction_end_date: Optional[str] = Field(default=None, description="ISO-8601")
    raw_notice_url: Optional[str] = Field(default=None)
    property_type: str = Field(description="RESIDENTIAL|COMMERCIAL|AGRICULTURAL|INDUSTRIAL|OTHERS")
    # 3-state RERA
    rera_status: Literal["REGISTERED", "NOT_FOUND_IN_NOTICE", "PARSE_FAILED"] = Field(
        default="NOT_FOUND_IN_NOTICE",
        description=(
            "REGISTERED=RERA number present; "
            "NOT_FOUND_IN_NOTICE=no mention; "
            "PARSE_FAILED=mentioned but could not extract number."
        )
    )
    rera_number: Optional[str] = Field(default=None)
    legal_encumbrances: Optional[str] = Field(
        default=None,
        description=(
            "Only disputes, liens, litigation, court stays, society dues or other "
            "encumbrances explicitly stated in the notice. Never an address. "
            "null if none are stated."
        ),
    )
    ai_summary: str = Field(description="2-3 sentence plain-English buyer summary")


# ---------------------------------------------------------------
# 3. MARKET RATE DICT — lives in scrapers/baanknet_scraper.py
#    Imported here only for compute_ai_insights (ibapi path)
# ---------------------------------------------------------------


# ---------------------------------------------------------------
# 4. PARSE RAW TEXT WITH GEMINI STRUCTURED OUTPUT
#    - Transient errors (timeout / 5xx / rate limit): exponential backoff, max 3 tries.
#    - Pydantic validation failure: exactly ONE repair retry that feeds the
#      validation error back to the model. If that also fails, raise and let the
#      caller send the record to the DLQ.
# ---------------------------------------------------------------
class EnrichmentError(RuntimeError):
    """Gemini could not produce a valid ParsedAuctionNotice."""


def parse_auction_notice(raw_text: str) -> ParsedAuctionNotice:
    import time
    from pydantic import ValidationError

    base_prompt = (
        "You are a real-estate legal document parser specializing in Indian bank "
        "SARFAESI e-auction notices for Mumbai Metropolitan Region properties. "
        "Extract structured data precisely. Convert all dates to ISO-8601. "
        "Title-case the locality. Classify the MMR submarket, using UNKNOWN when "
        "unsure. For rera_status use REGISTERED only if a RERA number is present, "
        "NOT_FOUND_IN_NOTICE if RERA is not mentioned, PARSE_FAILED if mentioned but "
        "unreadable. If a value is genuinely absent, return null rather than guessing."
        f"\n\nReturn JSON matching this schema: "
        f"{json.dumps(ParsedAuctionNotice.model_json_schema())}\n\nNotice:\n{raw_text}"
    )

    def _call(prompt: str) -> str:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-3.6-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ParsedAuctionNotice,
                    ),
                )
                return response.text
            except Exception as e:  # network / quota / timeout
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    raise EnrichmentError(f"Gemini quota exhausted: {e}") from e
                last_exc = e
                wait = 2 ** attempt
                logger.warning(f"Gemini call attempt {attempt + 1} failed ({e}); retry in {wait}s")
                time.sleep(wait)
        raise EnrichmentError(f"Gemini unavailable after 3 attempts: {last_exc}")

    text = _call(base_prompt)
    try:
        return ParsedAuctionNotice.model_validate_json(text)
    except ValidationError as ve:
        logger.warning(f"Gemini output failed validation, one repair retry: {str(ve)[:200]}")
        repair = (
            base_prompt
            + "\n\nYour previous answer was invalid JSON for the schema:\n"
            + text[:1500]
            + "\n\nValidation errors:\n" + str(ve)[:1000]
            + "\n\nReturn corrected JSON only."
        )
        text2 = _call(repair)
        try:
            return ParsedAuctionNotice.model_validate_json(text2)
        except ValidationError as ve2:
            raise EnrichmentError(f"Validation failed after repair retry: {str(ve2)[:300]}") from ve2


# ---------------------------------------------------------------
# 5. COMPUTE AI INSIGHTS
#    - Guardrailed discount: NULL when area is missing, benchmark is weak,
#      or the computed value is outside the [-50%, +90%] validity window.
#    - 3-state RERA used for risk index.
#    - Fill-rate signals tracked per listing.
# ---------------------------------------------------------------
def compute_ai_insights(parsed: ParsedAuctionNotice) -> dict:
    from scrapers.mmr_classifier import normalize_locality

    locality_key = normalize_locality(getattr(parsed, "locality", "") or "").lower()

    # --- Guardrailed discount ---
    # Re-use the scraper's discount logic (single source of truth)
    area_sqft = getattr(parsed, "area_sqft", None)
    discount_pct: Optional[float] = None
    discount_confidence = "NONE"
    if hasattr(parsed, "discount_confidence"):
        # BaankNet record: the scraper already computed a guardrailed discount
        # (plausibility checks + [-50%, +90%] window). Never recompute it here.
        discount_pct = parsed.discount_pct
        discount_confidence = parsed.discount_confidence
    elif area_sqft and area_sqft > 0 and parsed.property_type not in ("AGRICULTURAL", "INDUSTRIAL", "OTHERS"):
        from scrapers.baanknet_scraper import _MARKET_RATES, _DISCOUNT_LOW_THRESHOLD, _DISCOUNT_HIGH_THRESHOLD
        rate = None
        best_len = 0
        for key, r in _MARKET_RATES.items():
            if key in locality_key and len(key) > best_len:
                best_len = len(key)
                rate = r
        if rate:
            market_val = rate * area_sqft
            pct = round((market_val - parsed.reserve_price) / market_val * 100, 2)
            if _DISCOUNT_LOW_THRESHOLD <= pct <= _DISCOUNT_HIGH_THRESHOLD:
                discount_pct = pct
                discount_confidence = "HIGH" if best_len >= 8 else "MEDIUM"
            else:
                logger.warning(
                    f"Discount guardrail (ibapi): {parsed.locality} "
                    f"reserve=₹{parsed.reserve_price:,} area={area_sqft}sqft "
                    f"→ {pct:.1f}% (storing NULL)"
                )

    # --- Risk index ---
    risk_index = 10.0
    rationale_points = []

    rera_status = getattr(parsed, "rera_status", None)
    # BaankNet records (they carry discount_confidence) come from a listing API
    # that never publishes RERA, so "not found" means unknown, not unregistered.
    rera_unavailable_from_source = hasattr(parsed, "discount_confidence")
    if rera_status == "REGISTERED":
        rationale_points.append("RERA registration verified")
    elif rera_status == "PARSE_FAILED":
        risk_index += 10
        rationale_points.append("RERA mentioned but number could not be extracted")
    elif rera_unavailable_from_source:
        rationale_points.append("RERA status not published by the source")
    else:
        risk_index += 20
        rationale_points.append("No RERA registration found in notice")

    if parsed.legal_encumbrances:
        risk_index += 30
        rationale_points.append("Legal/financial encumbrance flagged: " + parsed.legal_encumbrances[:120])

    if discount_pct is not None:
        if discount_pct > 40:
            risk_index += 15
            rationale_points.append(f"Large valuation gap {discount_pct:.1f}% — verify title & possession")
        elif discount_pct < 5:
            rationale_points.append("Reserve price close to market rate — limited distress discount")

    risk_index = min(round(risk_index, 2), 100.0)

    # --- Field-level fill rates for this single record (aggregated per run in close_ingestion_run) ---
    has_auction_date  = parsed.auction_start_date is not None
    has_notice_url    = parsed.raw_notice_url is not None
    has_rera          = rera_status == "REGISTERED"

    return {
        "riskIndex":           risk_index,
        "valuationGapPct":     discount_pct,          # None when unreliable
        "discountConfidence":  discount_confidence,
        "reraStatus":          rera_status or "NOT_FOUND_IN_NOTICE",
        "rationale":           "; ".join(rationale_points) + "." if rationale_points else "",
        "summary":             parsed.ai_summary,
        "generatedAt":         datetime.now(timezone.utc).isoformat(),
        "_fillFlags": {        # stripped before storing in DB
            "hasAuctionDate": has_auction_date,
            "hasNoticeUrl":   has_notice_url,
            "hasRera":        has_rera,
        },
    }


# ---------------------------------------------------------------
# 6. POST STRUCTURED PAYLOAD TO SPRING BOOT BACKEND
#    Idempotent — 201 = inserted, 200 = updated, 204 = unchanged.
#    Returns (status_code, action_string).
# ---------------------------------------------------------------
def post_to_backend(
    parsed: Optional[ParsedAuctionNotice],
    ai_insights: dict,
    source: str = "BAANKNET",
    content_hash: Optional[str] = None,
    raw_payload: Optional[dict] = None,
) -> httpx.Response:

    from scrapers.baanknet_scraper import ParsedAuctionNotice as BaankNetParsed
    # Pull BaankNet-specific fields if the object has them
    area_sqft         = getattr(parsed, "area_sqft", None)
    built_up_area     = getattr(parsed, "built_up_area_sqft", None)
    possession_type   = getattr(parsed, "possession_type", None)
    type_of_action    = getattr(parsed, "type_of_action", None)
    property_sub_type = getattr(parsed, "property_sub_type", None)
    image_urls        = getattr(parsed, "image_urls", None)
    pincode           = getattr(parsed, "pincode", None)
    borrower_name     = getattr(parsed, "borrower_name", None)
    inspection_start  = getattr(parsed, "inspection_start", None)
    inspection_end    = getattr(parsed, "inspection_end", None)
    district          = getattr(parsed, "district", None)

    payload = {
        # Source identity
        "source":           source,
        "sourcePropertyId": parsed.property_id if parsed else None,
        "propertyId":       parsed.property_id if parsed else None,  # legacy compat
        "contentHash":      content_hash,

        # Property
        "title":            getattr(parsed, "title", None),
        "locality":         parsed.locality if parsed else None,
        "district":         district,
        "submarket":        parsed.submarket if parsed else None,
        "bankName":         parsed.bank_name if parsed else None,
        "propertyType":     parsed.property_type if parsed else None,
        "propertySubType":  property_sub_type,
        "pincode":          pincode,

        # Economics
        "reservePrice":     parsed.reserve_price if parsed else None,
        "emdAmount":        parsed.emd_amount if parsed else None,
        "areaSqft":         area_sqft,
        "builtUpAreaSqft":  built_up_area,

        # Dates
        "emdLastDate":       parsed.emd_last_date if parsed else None,
        "auctionStartDate":  parsed.auction_start_date if parsed else None,
        "auctionEndDate":    parsed.auction_end_date if parsed else None,
        "inspectionStart":   inspection_start,
        "inspectionEnd":     inspection_end,

        # Descriptive
        "possessionType":    possession_type,
        "typeOfAction":      type_of_action,
        "reraStatus":        getattr(parsed, "rera_status", None) if parsed else None,
        "reraRegistered":    (getattr(parsed, "rera_status", None) == "REGISTERED") if parsed else None,
        "reraNumber":        parsed.rera_number if parsed else None,
        "enrichmentStatus":  getattr(parsed, "enrichment_status", "OK") if parsed else "FAILED",
        "discountPct":       getattr(parsed, "discount_pct", None) if parsed else None,
        "discountConfidence": getattr(parsed, "discount_confidence", None) if parsed else None,
        "borrowerName":      borrower_name,
        "legalEncumbrances": parsed.legal_encumbrances if parsed else None,
        "rawNoticeUrl":      parsed.raw_notice_url if parsed else None,
        "imageUrls":         image_urls,

        # AI
        "aiInsights":        ai_insights,

        # Raw source payload stored verbatim
        "rawPayload":        raw_payload,
    }

    headers = {
        "Content-Type": "application/json",
        "X-Internal-Secret": INTERNAL_AUTH_SECRET,
    }

    logger.info(f"POSTing to {INGEST_ENDPOINT} [{source} / {payload.get('sourcePropertyId')}]")
    with httpx.Client(timeout=30.0) as http_client:
        response = http_client.post(INGEST_ENDPOINT, headers=headers, content=json.dumps(payload, default=str))
    return response


# ---------------------------------------------------------------
# 7. INGESTION RUN LIFECYCLE — open/close runs via backend API
# ---------------------------------------------------------------

def open_ingestion_run(source: str) -> Optional[str]:
    """Open a run record in the backend. Returns run_id or None on failure."""
    try:
        url = f"{SPRING_BACKEND_URL.rstrip('/')}/api/v1/internal/ingestion-runs"
        with httpx.Client(timeout=15.0) as c:
            resp = c.post(url,
                          headers={"Content-Type": "application/json",
                                   "X-Internal-Secret": INTERNAL_AUTH_SECRET},
                          content=json.dumps({"source": source, "workerVersion": os.getenv("RENDER_GIT_COMMIT", "local")}))
        if resp.status_code == 201:
            return str(resp.json().get("runId"))
    except Exception as e:
        logger.warning(f"Could not open ingestion run for {source}: {e}")
    return None


def close_ingestion_run(run_id: Optional[str], source: str, status: str,
                         found: int, inserted: int, updated: int, skipped: int,
                         error: Optional[str], seen_ids: list[str],
                         fill_rates: Optional[dict] = None) -> None:
    """Close a run record. Safe to call even if open_ingestion_run failed."""
    if not run_id:
        return
    try:
        url = f"{SPRING_BACKEND_URL.rstrip('/')}/api/v1/internal/ingestion-runs/{run_id}"
        body = {
            "status": status,
            "recordsFound": found,
            "recordsInserted": inserted,
            "recordsUpdated": updated,
            "recordsSkipped": skipped,
            "errorMessage": error,
            "seenPropertyIds": seen_ids,
        }
        if fill_rates:
            body["fillRates"] = fill_rates
        with httpx.Client(timeout=15.0) as c:
            c.patch(url,
                    headers={"Content-Type": "application/json",
                             "X-Internal-Secret": INTERNAL_AUTH_SECRET},
                    content=json.dumps(body))
    except Exception as e:
        logger.warning(f"Could not close ingestion run {run_id}: {e}")


# ---------------------------------------------------------------
# DEAD-LETTER QUEUE helpers (backend table: failed_enrichments)
# ---------------------------------------------------------------
def _internal_headers() -> dict:
    return {"Content-Type": "application/json", "X-Internal-Secret": INTERNAL_AUTH_SECRET}


def dlq_record_failure(source: str, property_id: Optional[str], raw_src: dict, error: str) -> None:
    """Park a failed enrichment. Never raises: DLQ trouble must not break ingestion."""
    if not property_id:
        return
    try:
        with httpx.Client(timeout=15.0) as c:
            c.post(f"{SPRING_BACKEND_URL.rstrip('/')}/api/v1/internal/failed-enrichments",
                   headers=_internal_headers(),
                   content=json.dumps({"source": source, "sourcePropertyId": property_id,
                                       "rawPayload": raw_src, "errorMessage": error[:1000]},
                                      default=str))
    except Exception as e:
        logger.warning(f"DLQ write failed for {property_id}: {e}")


def dlq_fetch_pending(source: str) -> list[dict]:
    """Unresolved DLQ entries (retry_count < 5), each with the stored raw payload."""
    try:
        with httpx.Client(timeout=15.0) as c:
            r = c.get(f"{SPRING_BACKEND_URL.rstrip('/')}/api/v1/internal/failed-enrichments",
                      params={"source": source}, headers=_internal_headers())
        if r.status_code == 200:
            return r.json()
    except Exception as e:
        logger.warning(f"DLQ fetch failed: {e}")
    return []


# ---------------------------------------------------------------
# BAANKNET PIPELINE
# ---------------------------------------------------------------

# Circuit breaker for the stale-listing sweep. The sweep marks every listing
# NOT in seen_ids as missing, so it is only safe after a complete scan:
#   - every district paginated to its last page, and
#   - scanned >= max(FLOOR, THRESHOLD * last healthy scan).
_CIRCUIT_BREAKER_FLOOR       = 300
_CIRCUIT_BREAKER_THRESHOLD   = 0.70

# Gemini budget per run. On the first run after a hash-definition change every
# listing looks changed, so this cap stops one run from spending the whole
# quota. Listings over the cap are stored with deterministic fields only and
# picked up by later runs.
MAX_ENRICHMENTS_PER_RUN = int(os.getenv("MAX_ENRICHMENTS_PER_RUN", "100"))


def _get_last_healthy_baanknet_count() -> int:
    """records_found of the most recent SUCCESS BaankNet run (0 if none)."""
    try:
        url = f"{SPRING_BACKEND_URL.rstrip('/')}/api/v1/internal/ingestion-runs/last-healthy?source=BAANKNET"
        with httpx.Client(timeout=10.0) as c:
            resp = c.get(url, headers={"X-Internal-Secret": INTERNAL_AUTH_SECRET})
        if resp.status_code == 200:
            return int(resp.json().get("recordsFound", 0))
    except Exception as e:
        logger.debug(f"Could not fetch last healthy count: {e}")
    return 0


def _get_known_hashes(source: str) -> set[str]:
    """Content hashes already stored for this source. Listings whose hash is in
    this set are unchanged and skip both Gemini and the POST."""
    try:
        url = f"{SPRING_BACKEND_URL.rstrip('/')}/api/v1/internal/source-records/hashes"
        with httpx.Client(timeout=30.0) as c:
            resp = c.get(url, params={"source": source},
                         headers={"X-Internal-Secret": INTERNAL_AUTH_SECRET})
        if resp.status_code == 200:
            hashes = {h for h in resp.json() if h}
            logger.info(f"Loaded {len(hashes)} known content hashes for {source}")
            return hashes
        logger.warning(f"Known-hash lookup returned HTTP {resp.status_code}; treating all listings as changed")
    except Exception as e:
        logger.warning(f"Known-hash lookup failed ({e}); treating all listings as changed")
    return set()


def _is_quota_error(exc: Exception) -> bool:
    text = str(exc)
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "quota" in text.lower()


def _sweep_decision(scan: dict, last_healthy: int) -> tuple[bool, str]:
    """Return (allow_sweep, reason). Pure function so it can be unit-tested."""
    scanned = scan.get("scanned", 0)
    if not scan.get("complete"):
        incomplete = [n for n, d in scan.get("per_district", {}).items() if not d["complete"]]
        return False, f"scan incomplete for {incomplete or 'unknown districts'}"
    min_expected = max(_CIRCUIT_BREAKER_FLOOR, int(last_healthy * _CIRCUIT_BREAKER_THRESHOLD))
    if scanned < min_expected:
        return False, (f"scanned={scanned} < min_expected={min_expected} "
                       f"(floor={_CIRCUIT_BREAKER_FLOOR}, last_healthy={last_healthy})")
    return True, f"scanned={scanned} >= min_expected={min_expected}"


def _run_baanknet_pipeline() -> tuple[int, int]:
    """
    Scrape BaankNet MMR, enrich changed listings with Gemini, POST to backend.
    Returns (success_count, failed_count).
    """
    from scrapers.baanknet_scraper import BaankNetScraper

    run_id = open_ingestion_run("BAANKNET")
    logger.info(f"--- BaankNet MMR scraper starting (run_id={run_id}) ---")

    inserted = updated = skipped = failed = 0
    run_error: Optional[str] = None
    total_processed = fill_auction_date = fill_notice_url = fill_rera_registered = 0

    # Item 4: load stored hashes so unchanged listings skip Gemini entirely.
    known_hashes = _get_known_hashes("BAANKNET")

    try:
        with BaankNetScraper() as scraper:
            results = scraper.fetch_mmr_listings(max_per_district=None,
                                                 known_hashes=known_hashes)
            scan = scraper.last_scan
    except Exception as exc:
        run_error = str(exc)
        logger.error(f"BaankNet fetch failed: {exc}")
        close_ingestion_run(run_id, "BAANKNET", "FAILED", 0, 0, 0, 0, run_error, [], fill_rates={})
        return 0, 0

    scanned = scan["scanned"]
    skipped = scan["unchanged"]
    logger.info(f"BaankNet: scanned {scanned}, unchanged {skipped}, "
                f"new/changed {len(results)}, complete={scan['complete']}")

    gemini_disabled = False
    enrichments_used = 0

    for i, (parsed, chash, raw_src) in enumerate(results):
        label = f"BaankNet {i+1}/{len(results)} [{parsed.property_id}]"

        raw_text = (
            f"Property ID: {parsed.property_id}\n"
            f"Bank Name: {parsed.bank_name}\n"
            f"Property Type: {parsed.property_type} / {parsed.property_sub_type}\n"
            f"Reserve Price (Rs): {parsed.reserve_price}\n"
            f"Area: {parsed.area_sqft} sq feet\n"
            f"EMD Last Date: {parsed.emd_last_date}\n"
            f"Auction Start Date: {parsed.auction_start_date}\n"
            f"Auction End Date: {parsed.auction_end_date}\n"
            f"Locality: {parsed.locality}\n"
            f"Possession Type: {parsed.possession_type}\n"
            f"Type of Action: {parsed.type_of_action}\n"
            f"Borrower Address (not an encumbrance): {(raw_src.get('borrowerAddress') or '')[:200]}\n"
            f"Source: {parsed.raw_notice_url}\n"
        )

        enriched = False
        skip_reason = None
        if gemini_disabled:
            skip_reason = "gemini quota exhausted earlier in this run"
        elif enrichments_used >= MAX_ENRICHMENTS_PER_RUN:
            skip_reason = f"MAX_ENRICHMENTS_PER_RUN={MAX_ENRICHMENTS_PER_RUN} reached"

        if skip_reason is None:
            enrichments_used += 1
            try:
                g = parse_auction_notice(raw_text)
                # Deterministic-first merge: Gemini only adds narrative, RERA and
                # legal text, and a submarket only when ours is UNKNOWN.
                if g.ai_summary:
                    parsed.ai_summary = g.ai_summary
                parsed.rera_status = g.rera_status
                parsed.rera_number = g.rera_number
                # Guard against the model echoing the borrower address back.
                addr = (raw_src.get("borrowerAddress") or "").strip().lower()
                enc = (g.legal_encumbrances or "").strip()
                if enc and not (addr and (enc.lower() in addr or addr in enc.lower())):
                    parsed.legal_encumbrances = enc
                if parsed.submarket == "UNKNOWN" and g.submarket != "UNKNOWN":
                    parsed.submarket = g.submarket
                parsed.enrichment_status = "OK"
                enriched = True
            except Exception as ai_exc:
                if _is_quota_error(ai_exc):
                    gemini_disabled = True
                    logger.error(f"{label}: Gemini quota exhausted; skipping Gemini for the rest of this run")
                    skip_reason = "gemini quota exhausted"
                else:
                    logger.warning(f"{label}: enrichment failed -> DLQ: {ai_exc}")
                    dlq_record_failure("BAANKNET", parsed.property_id, raw_src, str(ai_exc))
                    skip_reason = f"enrichment failed: {str(ai_exc)[:120]}"

        if not enriched:
            parsed.enrichment_status = "FAILED" if skip_reason and "failed" in skip_reason else "PENDING"

        ai_insights = compute_ai_insights(parsed)
        fill_flags = ai_insights.pop("_fillFlags", {})
        fill_auction_date    += bool(fill_flags.get("hasAuctionDate"))
        fill_notice_url      += bool(fill_flags.get("hasNoticeUrl"))
        fill_rera_registered += bool(fill_flags.get("hasRera"))
        total_processed += 1

        ai_insights.update({
            "areaSqft":         parsed.area_sqft,
            "builtUpAreaSqft":  parsed.built_up_area_sqft,
            "possessionType":   parsed.possession_type,
            "typeOfAction":     parsed.type_of_action,
            "propertySubType":  parsed.property_sub_type,
            "imageUrls":        parsed.image_urls[:5],
            "source":           "baanknet",
            "enrichmentStatus": parsed.enrichment_status,
        })
        if skip_reason:
            ai_insights["enrichmentSkipReason"] = skip_reason

        # Only store the hash once the listing is enriched. An unenriched listing
        # keeps a NULL hash, never matches known_hashes, and is retried next run
        # without any extra queue.
        stored_hash = chash if enriched else None
        ai_insights["contentHash"] = stored_hash

        try:
            response = post_to_backend(parsed, ai_insights, source="BAANKNET",
                                       content_hash=stored_hash, raw_payload=raw_src)
            if response.status_code == 201:
                inserted += 1
            elif response.status_code == 200:
                updated += 1
            elif response.status_code == 204:
                skipped += 1
            else:
                logger.error(f"{label} failed ({response.status_code}): {response.text[:200]}")
                failed += 1
        except Exception as post_exc:
            logger.error(f"{label} POST failed: {post_exc}")
            failed += 1

    # Item 3: circuit breaker before the stale-listing sweep.
    last_healthy = _get_last_healthy_baanknet_count()
    allow_sweep, reason = _sweep_decision(scan, last_healthy)
    if allow_sweep:
        logger.info(f"Stale-listing sweep allowed: {reason}")
        final_status = "SUCCESS" if failed == 0 else (
            "PARTIAL" if inserted + updated > 0 else "FAILED")
    else:
        logger.warning(f"Circuit breaker tripped, stale-listing sweep skipped: {reason}")
        final_status = "PARTIAL_ABORTED"
        run_error = (run_error + "; " if run_error else "") + f"sweep skipped: {reason}"

    fill_rates = {}
    if total_processed:
        fill_rates = {
            "auctionDateFillRate": round(fill_auction_date / total_processed, 3),
            "noticeUrlFillRate":   round(fill_notice_url / total_processed, 3),
            "reraExtractRate":     round(fill_rera_registered / total_processed, 3),
            "totalProcessed":      total_processed,
        }
        logger.info(f"Fill rates: {fill_rates}")
    logger.info(f"Gemini calls this run: {enrichments_used} (cap {MAX_ENRICHMENTS_PER_RUN}), "
                f"quota_exhausted={gemini_disabled}")

    close_ingestion_run(
        run_id, "BAANKNET", final_status,
        scanned, inserted, updated, skipped, run_error,
        scan["seen_ids"] if allow_sweep else [],
        fill_rates=fill_rates,
    )
    return inserted + updated, failed


# ---------------------------------------------------------------
# MAIN ENTRYPOINT
# ---------------------------------------------------------------
def main() -> int:
    logger.info("Starting Mumbai auctions ingestion cron run...")

    total_success, total_failed = 0, 0

    # --- Source 1: ibapi.in (Playwright scraper — kept for backward compat) ---
    logger.info("=== Source 1: ibapi.in (Playwright) ===")
    ibapi_run_id = open_ingestion_run("IBAPI")
    ibapi_found = ibapi_inserted = ibapi_updated = ibapi_skipped = ibapi_failed = 0
    ibapi_seen_ids: list[str] = []
    ibapi_error: Optional[str] = None

    try:
        listings = fetch_auction_notices(max_listings=10)
        ibapi_found = len(listings)
    except Exception as exc:
        ibapi_error = str(exc)
        logger.error(f"Failed to fetch listings from ibapi.in: {exc}")
        listings = []

    for i, listing in enumerate(listings):
        raw_text, source_url = listing_to_text(listing)
        logger.info(f"Processing ibapi listing {i + 1}/{len(listings)}: {source_url}")
        try:
            parsed = parse_auction_notice(raw_text)
            if parsed.raw_notice_url is None:
                parsed.raw_notice_url = source_url
            if parsed.property_id:
                ibapi_seen_ids.append(parsed.property_id)
            ai_insights = compute_ai_insights(parsed)
            ai_insights["source"] = "ibapi"
        except Exception as ai_exc:
            logger.warning(f"AI parsing failed for ibapi listing {i + 1}: {ai_exc}")
            parsed = None
            ai_insights = {"error": str(ai_exc), "rawText": raw_text[:500], "source": "ibapi"}

        try:
            response = post_to_backend(parsed, ai_insights, source="IBAPI")
            if response.status_code == 201:
                ibapi_inserted += 1
                total_success += 1
            elif response.status_code == 200:
                ibapi_updated += 1
                total_success += 1
            elif response.status_code == 204:
                ibapi_skipped += 1
            else:
                logger.error(f"ibapi listing {i+1} failed ({response.status_code}): {response.text}")
                ibapi_failed += 1
                total_failed += 1
        except Exception as post_exc:
            logger.error(f"POST failed for ibapi listing {i + 1}: {post_exc}")
            ibapi_failed += 1
            total_failed += 1

    ibapi_status = "SUCCESS" if ibapi_failed == 0 else ("PARTIAL" if ibapi_inserted + ibapi_updated > 0 else "FAILED")
    if ibapi_error and ibapi_found == 0:
        ibapi_status = "FAILED"
    close_ingestion_run(ibapi_run_id, "IBAPI", ibapi_status,
                         ibapi_found, ibapi_inserted, ibapi_updated, ibapi_skipped,
                         ibapi_error, ibapi_seen_ids, fill_rates={})
    logger.info(f"ibapi.in: {ibapi_inserted} inserted, {ibapi_updated} updated, "
                f"{ibapi_skipped} skipped, {ibapi_failed} failed")

    # --- Source 2: BaankNet MMR (httpx, no Playwright) ---
    logger.info("=== Source 2: BaankNet MMR (httpx) ===")
    bn_success, bn_failed = _run_baanknet_pipeline()
    total_success += bn_success
    total_failed += bn_failed

    logger.info(
        f"Run complete — {total_success} total succeeded, "
        f"{total_failed} total failed "
        f"(ibapi + baanknet combined)"
    )
    return 0 if total_failed == 0 else 1


# ---------------------------------------------------------------
# HTTP SERVER — triggered externally (GitHub Actions / cron-job.org)
# ---------------------------------------------------------------
from flask import Flask, jsonify

app = Flask(__name__)


@app.route("/run", methods=["POST"])
def run_pipeline():
    exit_code = main()
    status = "ok" if exit_code == 0 else "error"
    return jsonify({"status": status}), 200 if exit_code == 0 else 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    app.run(host="0.0.0.0", port=port)
