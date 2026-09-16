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


# ---------------------------------------------------------------
# 1. MOCK RAW SOURCE DATA
#    A realistic, messy public SARFAESI e-auction notice — the kind
#    scraped from a bank website / newspaper PDF / OCR pipeline.
# ---------------------------------------------------------------
RAW_AUCTION_NOTICE_TEXT = """
STATE BANK OF INDIA
STRESSED ASSETS RECOVERY BRANCH, MUMBAI
E-AUCTION SALE NOTICE FOR SALE OF IMMOVABLE PROPERTY
(Under SARFAESI Act 2002, read with Rule 8 & 9 of the Security Interest
(Enforcement) Rules, 2002)

Notice is hereby given to the public in general and in particular to the
Borrower(s) and Guarantor(s) that the below described immovable property
mortgaged to State Bank of India, will be sold by way of e-auction on
"AS IS WHERE IS, AS IS WHAT IS AND WITHOUT RECOURSE BASIS" for realization
of Bank's dues from M/s Lakeview Exports Pvt Ltd & Ors.

DESCRIPTION OF THE IMMOVABLE PROPERTY:
Flat No. 704, 7th Floor, "Hiranandani Meadows", Near Powai Lake,
Powai, Mumbai - 400076. Carpet Area admeasuring approx. 910 sq.ft.
(RERA carpet area). The said building is registered with MahaRERA
bearing registration No. P51800019822. The unit is presently locked
and possession is with the bank under symbolic possession dated
02-Jan-2026. There is a pending dispute regarding an unpaid society
maintenance lien of approx. Rs. 3,80,000/- - bidders are advised to
conduct independent legal and financial due diligence before bidding.

Reserve Price: Rs. 2,15,00,000/- (Rupees Two Crore Fifteen Lakh Only)
EMD (Earnest Money Deposit): Rs. 21,50,000/- (10% of reserve price)
Bid Increment Amount: Rs. 2,00,000/-

Date of e-Auction: 12th December 2026, between 11:00 AM to 1:00 PM (with
unlimited extension of 5 minutes each)
Last date for submission of EMD & KYC documents: 8th December 2026, 5:00 PM
Date of Inspection of property: 3rd & 4th December 2026, 11 AM to 4 PM
(prior appointment mandatory)

For any queries, contact: Mr. Suresh Nair, Chief Manager (Recovery),
SBI SARB Mumbai, Contact No: 022-6XXXXXXX

Authorized Officer, State Bank of India
"""


# ---------------------------------------------------------------
# 2. STRICT PYDANTIC SCHEMA — mirrors the Java AuctionIngestRequest DTO
# ---------------------------------------------------------------
class ParsedAuctionNotice(BaseModel):
    locality: str = Field(description="Mumbai locality/neighbourhood, e.g. 'Powai'")
    submarket: Literal["SOUTH_MUMBAI", "WESTERN_SUBURBS", "CENTRAL_MUMBAI"] = Field(
        description=(
            "Classify into exactly one of these three Mumbai regions. "
            "SOUTH_MUMBAI = Colaba/Worli/Bandra south of Mahim; "
            "WESTERN_SUBURBS = Bandra north through Andheri/Powai/Borivali; "
            "CENTRAL_MUMBAI = Dadar/Parel/Chembur/Kurla/Thane corridor."
        )
    )
    bank_name: str = Field(description="Name of the bank issuing the auction notice")
    reserve_price: int = Field(description="Reserve price in whole INR rupees, numeric only, no commas")
    carpet_area: float = Field(description="Carpet area in square feet")
    auction_date: str = Field(description="ISO-8601 date-time of the e-auction, e.g. 2026-12-12T11:00:00")
    raw_notice_url: Optional[str] = Field(default=None, description="Source URL of the notice, if known")

    property_type: str = Field(
        description="One of: RESIDENTIAL_APARTMENT, COMMERCIAL_OFFICE, RETAIL_SHOP, INDUSTRIAL_UNIT, PLOT_LAND, WAREHOUSE"
    )
    rera_registered: bool = Field(description="Whether a MahaRERA registration number is present")
    rera_number: Optional[str] = Field(default=None)
    legal_encumbrances: Optional[str] = Field(
        default=None, description="Summary of any disputes, liens, or litigations mentioned"
    )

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

    market_price_estimate = round(rate_per_sqft * parsed.carpet_area)
    valuation_gap_pct = round(
        ((market_price_estimate - parsed.reserve_price) / market_price_estimate) * 100, 2
    ) if market_price_estimate > 0 else 0.0

    # --- Risk index heuristic (0 = low risk, 100 = high risk) ---
    risk_index = 10.0  # base risk for any distress-sale/SARFAESI property
    rationale_points = []

    if not parsed.rera_registered:
        risk_index += 20
        rationale_points.append("Property is not RERA registered")
    else:
        rationale_points.append("RERA registration verified")

    if parsed.legal_encumbrances:
        risk_index += 30
        rationale_points.append("Legal/financial encumbrance flagged in notice: " + parsed.legal_encumbrances[:120])

    if valuation_gap_pct > 40:
        risk_index += 15
        rationale_points.append(f"Unusually large valuation gap of {valuation_gap_pct}% — verify title & possession")
    elif valuation_gap_pct < 5:
        rationale_points.append("Reserve price is close to market rate — limited distress discount")

    risk_index = min(round(risk_index, 2), 100.0)

    return {
        "riskIndex": risk_index,
        "valuationGapPct": valuation_gap_pct,
        "marketPriceEstimateInr": market_price_estimate,
        "rationale": "; ".join(rationale_points) + ".",
        "summary": parsed.ai_summary,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------
# 6. POST STRUCTURED PAYLOAD TO SPRING BOOT BACKEND
# ---------------------------------------------------------------
def post_to_backend(parsed: Optional[ParsedAuctionNotice], ai_insights: dict) -> httpx.Response:
    payload = {
        "locality": parsed.locality if parsed else None,
        "submarket": parsed.submarket if parsed else None,
        "bankName": parsed.bank_name if parsed else None,
        "reservePrice": parsed.reserve_price if parsed else None,
        "carpetArea": parsed.carpet_area if parsed else None,
        "auctionDate": parsed.auction_date if parsed else None,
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
        try:
            parsed = parse_auction_notice(RAW_AUCTION_NOTICE_TEXT)
            logger.info(f"Parsed notice: {parsed.model_dump_json()}")
            ai_insights = compute_ai_insights(parsed)
            logger.info(f"Computed AI insights: {json.dumps(ai_insights)}")
        except Exception as ai_exc:
            logger.warning(f"AI parsing failed, storing raw fallback: {ai_exc}")
            parsed = None
            ai_insights = {"error": str(ai_exc), "rawText": RAW_AUCTION_NOTICE_TEXT[:500]}

        response = post_to_backend(parsed, ai_insights)

        if response.status_code in (200, 201):
            logger.info(f"Ingestion SUCCESS ({response.status_code}): {response.text}")
            return 0
        else:
            logger.error(f"Ingestion FAILED ({response.status_code}): {response.text}")
            return 1

    except Exception as exc:
        logger.exception(f"Unhandled error during ingestion run: {exc}")
        return 1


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
