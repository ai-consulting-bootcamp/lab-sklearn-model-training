import argparse
import base64
import json
import os
from pathlib import Path
from urllib.request import urlopen


# Step 1: API client
def make_client():
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(Path(__file__).with_name(".env"))
    key = os.getenv("CODEX_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise SystemExit("Set CODEX_API_KEY in .env before running the lab.")
    return OpenAI(api_key=key, timeout=45, max_retries=2)


# Step 2: Dataset
def load_products():
    url = (
        "https://datasets-server.huggingface.co/rows"
        "?dataset=ashraq%2Ffashion-product-images-small"
        "&config=default&split=train&offset=0&length=12"
    )
    with urlopen(url, timeout=30) as response:
        rows = json.load(response)["rows"]
    return [
        {
            "id": row["id"],
            "name": row["productDisplayName"],
            "category": row["articleType"],
            "price": 29.99,  # Sample price for the lab
            "image_url": row["image"]["src"],
        }
        for row in (item["row"] for item in rows)
    ]


# Step 3: Image encoding
def encode_image(product):
    with urlopen(product["image_url"], timeout=30) as response:
        image = response.read()
    if image.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif image.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    else:
        raise ValueError("Expected a JPEG or PNG image.")
    encoded = base64.b64encode(image).decode("ascii")
    return f"data:{mime};base64,{encoded}"


# Step 4: Prompt
def listing_prompt(product):
    return f"""Write an e-commerce listing using the photo and product details.
Name: {product['name']}
Category: {product['category']}
Sample price: ${product['price']:.2f}

Return a JSON object with title (up to 60 characters), description (150-200 words), features (5–7 strings), and keywords (10–15 comma-separated phrases).
Write the description as four paragraphs of 45 to 50 words each. Count
the description words before returning the JSON and expand any draft under 150 words. Describe visible details,
styling and use cases. Avoid guessing materials or specifications."""


# Step 5: Vision request
def generate_listing(client, product):
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        input=[{"role": "user", "content": [
            {"type": "input_text", "text": listing_prompt(product)},
            {"type": "input_image", "image_url": encode_image(product), "detail": "low"},
        ]}],
        text={"format": {"type": "json_object"}},
        store=False,
    )
    listing = json.loads(response.output_text)
    fields = {"title": str, "description": str, "features": list, "keywords": str}
    if not isinstance(listing, dict) or any(
        not isinstance(listing.get(field), kind) or not listing[field] for field, kind in fields.items()
    ) or not all(isinstance(feature, str) for feature in listing["features"]):
        raise ValueError("Listing has missing or invalid fields.")
    return {field: listing[field] for field in fields}


# Steps 6 and 7: Batch output and errors
def process_products(client, products):
    from openai import APIError

    results = {"listings": [], "failures": []}
    for product in products:
        details = {field: product[field] for field in ("id", "name", "category", "price")}
        try:
            results["listings"].append({**details, **generate_listing(client, product)})
        except (APIError, ValueError, OSError) as error:
            results["failures"].append({**details, "error": type(error).__name__})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=range(1, 13), default=3)
    parser.add_argument("--output", type=Path, default=Path("listings.json"))
    args = parser.parse_args()

    client = make_client()
    try:
        products = load_products()
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise SystemExit(f"Dataset download failed ({type(error).__name__}).") from None
    results = process_products(client, products[:args.count])
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(results['listings'])} listings and {len(results['failures'])} failures to {args.output}")


if __name__ == "__main__":
    main()
