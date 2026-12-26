from dotenv import load_dotenv
load_dotenv()
import os
from google import genai
from google.genai import types
from supabase import create_client

ai = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
db = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SECRET_KEY"])

# Only these fields reach the model: no borrower name or address
FIELDS = ["property_type", "property_sub_type", "locality", "submarket", "bank_name",
          "reserve_price", "area_sqft", "possession_type", "auction_start_date",
          "raw_notice_url"]

def to_text(row):
    return ", ".join(f"{f}: {row[f]}" for f in FIELDS if row.get(f) is not None)

def embed(text):
    result = ai.models.embed_content(
        model="gemini-embedding-2",
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768),
    )
    return result.embeddings[0].values

def index_new_rows():
    rows = db.table("auctions").select("*").is_("embedding", "null").execute().data
    for row in rows:
        db.table("auctions").update({"embedding": embed(to_text(row))}) \
          .eq("id", row["id"]).execute()

def ask(question, max_price=None, area=None):
    rows = db.rpc("match_auctions", {
        "query_embedding": embed(question),
        "max_price": max_price,
        "area": area,
    }).execute().data
    if not rows:
        return "No matching upcoming auctions found."

    context = "\n".join(to_text(r) for r in rows)
    prompt = (
        "Answer using only the listings below. Cite each listing's URL. "
        "If they don't answer the question, say so.\n\n"
        f"Listings:\n{context}\n\nQuestion: {question}"
    )
    return ai.models.generate_content(model="gemini-3.6-flash", contents=prompt).text

if __name__ == "__main__":
    index_new_rows()
    print(ask("Flats in Andheri with physical possession",
              max_price=10_000_000, area="WESTERN_SUBURBS"))