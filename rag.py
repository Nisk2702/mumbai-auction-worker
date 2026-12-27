from dotenv import load_dotenv
load_dotenv()
import os
from google import genai
from google.genai import types
from supabase import create_client

ai = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
db = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SECRET_KEY"])

# Fields that are embedded. Do not change this list without re-embedding every
# row: vectors built from different text are not comparable.
# No borrower name or address ever reaches the model.
EMBED_FIELDS = ["property_type", "property_sub_type", "locality", "submarket",
                "bank_name", "reserve_price", "area_sqft", "possession_type"]

# Fields shown to the model when answering: the embedded fields plus the dates
# and the URL it must cite. Column names match the auctions table.
CONTEXT_FIELDS = EMBED_FIELDS + ["auction_date", "auction_end_date", "source_url"]


class QuotaExhausted(RuntimeError):
    """Gemini returned 429 / RESOURCE_EXHAUSTED."""


def _is_quota_error(exc):
    return getattr(exc, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(exc)


def to_text(row, fields=EMBED_FIELDS):
    parts = []
    for f in fields:
        value = row.get(f)
        if value is not None:
            parts.append(f"{f}: {value}")
        elif f == "auction_date":
            parts.append("auction_date: not announced")
    return ", ".join(parts)


def embed(text):
    try:
        result = ai.models.embed_content(
            model="gemini-embedding-2",
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
    except Exception as e:
        if _is_quota_error(e):
            raise QuotaExhausted(str(e)) from e
        raise
    return result.embeddings[0].values


def index_new_rows():
    """Embed rows that have no vector yet. Each row is saved as soon as it is
    embedded, so a run cut short by quota resumes where it stopped."""
    rows = (db.table("auctions").select("id," + ",".join(EMBED_FIELDS))
            .is_("embedding", "null").execute().data)
    done = 0
    try:
        for row in rows:
            db.table("auctions").update({"embedding": embed(to_text(row))}) \
              .eq("id", row["id"]).execute()
            done += 1
    except QuotaExhausted:
        print(f"Gemini quota exhausted: embedded {done}/{len(rows)} rows this run. "
              f"Rerun later to embed the remaining {len(rows) - done}.")
        return done
    print(f"Embedded {done} new rows.")
    return done


def ask(question, max_price=None, area=None):
    try:
        rows = db.rpc("match_auctions", {
            "query_embedding": embed(question),
            "max_price": max_price,
            "area": area,
        }).execute().data
        if not rows:
            return "No matching upcoming auctions found."

        context = "\n".join(to_text(r, CONTEXT_FIELDS) for r in rows)
        prompt = (
            "Answer using only the listings below. Cite each listing's source_url. "
            "If they don't answer the question, say so.\n\n"
            f"Listings:\n{context}\n\nQuestion: {question}"
        )
        return ai.models.generate_content(model="gemini-3.6-flash", contents=prompt).text
    except QuotaExhausted:
        return "Search is unavailable: the Gemini quota is exhausted."
    except Exception as e:
        if _is_quota_error(e):
            return "Search is unavailable: the Gemini quota is exhausted."
        raise


if __name__ == "__main__":
    index_new_rows()
    print(ask("Flats in Andheri with physical possession",
              max_price=10_000_000, area="WESTERN_SUBURBS"))
