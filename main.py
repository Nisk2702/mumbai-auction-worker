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
# 2. STRICT PYDANTIC SCHEMA — mirrors the Java AuctionIngestRequest DTO
# ---------------------------------------------------------------
class ParsedAuctionNotice(BaseModel):
    property_id: Optional[str] = Field(default=None, description="Unique property ID e.g. BARB00622020004")
    locality: str = Field(description="City/locality of the property e.g. 'Kandivali East'")
    submarket: Literal["SOUTH_MUMBAI", "WESTERN_SUBURBS", "CENTRAL_MUMBAI"] = Field(
        description=(
            "Classify into exactly one of these three Mumbai regions. "
            "SOUTH_MUMBAI = Colaba/Worli/Bandra south of Mahim; "
            "WESTERN_SUBURBS = Bandra north through Andheri/Powai/Borivali; "
            "CENTRAL_MUMBAI = Dadar/Parel/Chembur/Kurla/Thane corridor."
        )
    )
    bank_name: str = Field(description="Name of the bank e.g. 'BANK OF BARODA'")
    reserve_price: int = Field(description="Reserve price in whole INR rupees, numeric only, no commas")
    emd_amount: Optional[int] = Field(default=None, description="EMD amount in whole INR rupees, numeric only")
    emd_last_date: Optional[str] = Field(default=None, description="EMD last date in ISO-8601 format")
    auction_start_date: Optional[str] = Field(default=None, description="Auction start date in ISO-8601 format")
    auction_end_date: Optional[str] = Field(default=None, description="Auction end date in ISO-8601 format")
    raw_notice_url: Optional[str] = Field(default=None, description="Source URL of the listing")
    property_type: str = Field(description="One of: RESIDENTIAL, COMMERCIAL, AGRICULTURAL, INDUSTRIAL, OTHERS")
    rera_registered: bool = Field(description="Whether a MahaRERA registration number is present")
    rera_number: Optional[str] = Field(default=None)
    legal_encumbrances: Optional[str] = Field(default=None, description="Any disputes or liens mentioned")
    ai_summary: str = Field(description="A crisp 2-3 sentence plain-English summary of this auction for a buyer")


# ---------------------------------------------------------------
# 3. MOCK MUMBAI MARKET PRICE DICTIONARY (Rs. per sq.ft, carpet area)
#    In production this would come from a live comps API / internal DB.
# ---------------------------------------------------------------
MUMBAI_MARKET_RATE_PER_SQFT = {
    "powai": 26500,
    "andheri east": 24500,
    "andheri west": 27500,
    "bandra west": 55000,
    "bandra east": 34000,
    "worli": 62000,
    "lower parel": 45000,
    "thane west": 15500,
    "goregaon east": 21000,
    "chembur": 22500,
    "malad west": 19500,
}
DEFAULT_MARKET_RATE_PER_SQFT = 20000  # fallback for unmapped localities


# ---------------------------------------------------------------
# 4. PARSE RAW TEXT WITH OPENAI STRUCTURED OUTPUTS
# ---------------------------------------------------------------
def parse_auction_notice(raw_text: str) -> ParsedAuctionNotice:
    import time
    logger.info("Parsing raw auction notice via Gemini structured outputs...")
    prompt = (
        "You are a real-estate legal document parser specializing in Indian bank "
        "SARFAESI e-auction notices for Mumbai properties. Extract structured data "
        "precisely. Convert all dates to ISO-8601. Normalize the locality name and "
        "classify the correct Mumbai submarket. If a value is genuinely absent, "
        f"return null rather than guessing.\n\nReturn JSON matching this schema: "
        f"{json.dumps(ParsedAuctionNotice.model_json_schema())}\n\nNotice:\n{raw_text}"
    )
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model="gemini-3.6-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ParsedAuctionNotice,
                ),
            )
            return ParsedAuctionNotice.model_validate_json(response.text)
        except Exception as e:
            if attempt == 3:
                raise
            wait = 2 ** attempt
            logger.warning(f"Gemini attempt {attempt + 1} failed ({e}), retrying in {wait}s...")
            time.sleep(wait)


# ---------------------------------------------------------------
# 5. COMPUTE AI INSIGHTS (matches the ai_insights JSONB shape)
# ---------------------------------------------------------------
def compute_ai_insights(parsed: ParsedAuctionNotice) -> dict:
    locality_key = parsed.locality.strip().lower()
    rate_per_sqft = MUMBAI_MARKET_RATE_PER_SQFT.get(locality_key, DEFAULT_MARKET_RATE_PER_SQFT)

    valuation_gap_pct = round(
        ((rate_per_sqft - parsed.reserve_price) / rate_per_sqft) * 100, 2
    ) if rate_per_sqft > 0 else 0.0

    risk_index = 10.0
    rationale_points = []

    if not parsed.rera_registered:
        risk_index += 20
        rationale_points.append("Property is not RERA registered")
    else:
        rationale_points.append("RERA registration verified")

    if parsed.legal_encumbrances:
        risk_index += 30
        rationale_points.append("Legal/financial encumbrance flagged: " + parsed.legal_encumbrances[:120])

    if valuation_gap_pct > 40:
        risk_index += 15
        rationale_points.append(f"Large valuation gap of {valuation_gap_pct}% — verify title & possession")
    elif valuation_gap_pct < 5:
        rationale_points.append("Reserve price is close to market rate — limited distress discount")

    risk_index = min(round(risk_index, 2), 100.0)

    return {
        "riskIndex": risk_index,
        "valuationGapPct": valuation_gap_pct,
        "marketRatePerSqft": rate_per_sqft,
        "rationale": "; ".join(rationale_points) + ".",
        "summary": parsed.ai_summary,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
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
        "reraRegistered":    parsed.rera_registered if parsed else None,
        "reraNumber":        parsed.rera_number if parsed else None,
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
                         error: Optional[str], seen_ids: list[str]) -> None:
    """Close a run record. Safe to call even if open_ingestion_run failed."""
    if not run_id:
        return
    try:
        url = f"{SPRING_BACKEND_URL.rstrip('/')}/api/v1/internal/ingestion-runs/{run_id}"
        with httpx.Client(timeout=15.0) as c:
            c.patch(url,
                    headers={"Content-Type": "application/json",
                             "X-Internal-Secret": INTERNAL_AUTH_SECRET},
                    content=json.dumps({
                        "status": status,
                        "recordsFound": found,
                        "recordsInserted": inserted,
                        "recordsUpdated": updated,
                        "recordsSkipped": skipped,
                        "errorMessage": error,
                        "seenPropertyIds": seen_ids,
                    }))
    except Exception as e:
        logger.warning(f"Could not close ingestion run {run_id}: {e}")


# ---------------------------------------------------------------
# BAANKNET PIPELINE — imported here to keep the import near usage
# ---------------------------------------------------------------
def _run_baanknet_pipeline() -> tuple[int, int]:
    """
    Scrape BaankNet MMR listings, enrich with Gemini, and POST to backend.
    Returns (success_count, failed_count).
    """
    from scrapers.baanknet_scraper import BaankNetScraper

    run_id = open_ingestion_run("BAANKNET")
    logger.info(f"--- BaankNet MMR scraper starting (run_id={run_id}) ---")

    found = inserted = updated = skipped = failed = 0
    seen_ids: list[str] = []
    run_error: Optional[str] = None

    try:
        with BaankNetScraper() as scraper:
            results = scraper.fetch_mmr_listings(max_per_district=50)
        found = len(results)
    except Exception as exc:
        run_error = str(exc)
        logger.error(f"BaankNet fetch failed: {exc}")
        close_ingestion_run(run_id, "BAANKNET", "FAILED", 0, 0, 0, 0, run_error, [])
        return 0, 0

    if not results:
        logger.info("BaankNet: no new or changed listings this run.")
        close_ingestion_run(run_id, "BAANKNET", "SUCCESS", 0, 0, 0, 0, None, [])
        return 0, 0

    logger.info(f"BaankNet: {found} new/changed listings to process")

    for i, (parsed, content_hash, raw_src) in enumerate(results):
        label = f"BaankNet {i+1}/{found} [{parsed.property_id}]"
        seen_ids.append(parsed.property_id)

        # Build enrichment text for Gemini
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
            f"Borrower Address: {(parsed.legal_encumbrances or '')[:200]}\n"
            f"Source: {parsed.raw_notice_url}\n"
        )

        try:
            gemini_parsed = parse_auction_notice(raw_text)
            gemini_parsed.raw_notice_url = parsed.raw_notice_url
            if not gemini_parsed.property_id:
                gemini_parsed.property_id = parsed.property_id
            ai_insights = compute_ai_insights(gemini_parsed)
            ai_insights["contentHash"]      = content_hash
            ai_insights["areaSqft"]         = parsed.area_sqft
            ai_insights["builtUpAreaSqft"]  = parsed.built_up_area_sqft
            ai_insights["possessionType"]   = parsed.possession_type
            ai_insights["typeOfAction"]     = parsed.type_of_action
            ai_insights["propertySubType"]  = parsed.property_sub_type
            ai_insights["imageUrls"]        = parsed.image_urls[:5]
            ai_insights["source"]           = "baanknet"
            final_parsed = gemini_parsed
        except Exception as ai_exc:
            logger.warning(f"{label}: Gemini failed, using raw BaankNet data: {ai_exc}")
            final_parsed = parsed
            ai_insights = {
                "summary": parsed.ai_summary,
                "contentHash": content_hash,
                "areaSqft": parsed.area_sqft,
                "possessionType": parsed.possession_type,
                "typeOfAction": parsed.type_of_action,
                "propertySubType": parsed.property_sub_type,
                "imageUrls": parsed.image_urls[:5],
                "source": "baanknet",
                "error": str(ai_exc),
            }

        try:
            response = post_to_backend(
                final_parsed, ai_insights,
                source="BAANKNET",
                content_hash=content_hash,
                raw_payload=raw_src,
            )
            if response.status_code == 201:
                logger.info(f"{label} inserted")
                inserted += 1
            elif response.status_code == 200:
                logger.info(f"{label} updated")
                updated += 1
            elif response.status_code == 204:
                logger.debug(f"{label} skipped (unchanged)")
                skipped += 1
            else:
                logger.error(f"{label} failed ({response.status_code}): {response.text[:200]}")
                failed += 1
        except Exception as post_exc:
            logger.error(f"{label} POST failed: {post_exc}")
            failed += 1

    final_status = "SUCCESS" if failed == 0 else ("PARTIAL" if inserted + updated > 0 else "FAILED")
    close_ingestion_run(run_id, "BAANKNET", final_status,
                         found, inserted, updated, skipped,
                         run_error, seen_ids)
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
                         ibapi_error, ibapi_seen_ids)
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
