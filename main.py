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
# ---------------------------------------------------------------
def post_to_backend(parsed: Optional[ParsedAuctionNotice], ai_insights: dict) -> httpx.Response:
    payload = {
        "propertyId": parsed.property_id if parsed else None,
        "locality": parsed.locality if parsed else None,
        "submarket": parsed.submarket if parsed else None,
        "bankName": parsed.bank_name if parsed else None,
        "reservePrice": parsed.reserve_price if parsed else None,
        "emdAmount": parsed.emd_amount if parsed else None,
        "emdLastDate": parsed.emd_last_date if parsed else None,
        "auctionStartDate": parsed.auction_start_date if parsed else None,
        "auctionEndDate": parsed.auction_end_date if parsed else None,
        "rawNoticeUrl": parsed.raw_notice_url if parsed else None,
        "propertyType": parsed.property_type if parsed else None,
        "reraRegistered": parsed.rera_registered if parsed else None,
        "reraNumber": parsed.rera_number if parsed else None,
        "legalEncumbrances": parsed.legal_encumbrances if parsed else None,
        "aiInsights": ai_insights,
    }

    headers = {
        "Content-Type": "application/json",
        "X-Internal-Secret": INTERNAL_AUTH_SECRET,
    }

    logger.info(f"POSTing structured payload to {INGEST_ENDPOINT} ...")
    with httpx.Client(timeout=500.0) as http_client:
        # wake up Render free tier before sending payload
        try:
            http_client.get(f"{SPRING_BACKEND_URL.rstrip('/')}/actuator/health", timeout=60.0)
        except Exception:
            pass
        response = http_client.post(INGEST_ENDPOINT, headers=headers, content=json.dumps(payload))
    return response


# ---------------------------------------------------------------
# MAIN ENTRYPOINT
# ---------------------------------------------------------------
def main() -> int:
    logger.info("Starting Mumbai auctions ingestion cron run...")

    try:
        listings = fetch_auction_notices(max_listings=10)
    except Exception as exc:
        logger.error(f"Failed to fetch listings from ibapi.in: {exc}")
        return 1

    if not listings:
        logger.warning("No listings returned from ibapi.in, exiting.")
        return 0

    success, failed = 0, 0
    for i, listing in enumerate(listings):
        raw_text, source_url = listing_to_text(listing)
        logger.info(f"Processing listing {i + 1}/{len(listings)}: {source_url}")
        try:
            parsed = parse_auction_notice(raw_text)
            if parsed.raw_notice_url is None:
                parsed.raw_notice_url = source_url
            ai_insights = compute_ai_insights(parsed)
            logger.info(f"Listing {i + 1} parsed: {parsed.model_dump_json()}")
        except Exception as ai_exc:
            logger.warning(f"AI parsing failed for listing {i + 1}, storing fallback: {ai_exc}")
            parsed = None
            ai_insights = {"error": str(ai_exc), "rawText": raw_text[:500]}

        try:
            response = post_to_backend(parsed, ai_insights)
            if response.status_code in (200, 201):
                logger.info(f"Listing {i + 1} ingested OK ({response.status_code})")
                success += 1
            else:
                logger.error(f"Listing {i + 1} failed ({response.status_code}): {response.text}")
                failed += 1
        except Exception as post_exc:
            logger.error(f"POST failed for listing {i + 1}: {post_exc}")
            failed += 1

    logger.info(f"Run complete — {success} succeeded, {failed} failed out of {len(listings)}")
    return 0 if failed == 0 else 1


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
