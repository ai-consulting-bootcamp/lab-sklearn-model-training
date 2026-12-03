# Product listing lab

[Python code](product_listings.py) · [Dependencies](requirements.txt)

1. Load the API key from `.env`.
2. Load 12 fashion products. I used $29.99 as a sample price because the dataset has no price column.
3. Encode each product photo as Base64.
4. Build a prompt for a title, description, features and keywords.
5. Send the photo and prompt to the OpenAI Responses API and parse the JSON.
6. Save listings and failures in `listings.json`.
7. Record request and parsing errors and continue with the next product.

## Run

From the lab folder, `python product_listings.py --count 3` used the first three products and saved three listings with zero failures. [Live output](listings.json)

## Evidence

Hugging Face returned 12 rows with image links. The first three were a shirt (15970), jeans (39386), and a watch (59263).

I tested the batch locally with two sample products and a simulated missing image between them. The test checked the image encoding and prompt, parsed two mock responses, and recorded one `URLError`. [Local test output](local_test_output.json)

## Limitation

The first run gave descriptions under 150 words. I asked for four paragraphs and reran it. The final descriptions had 194, 188, and 160 words.

[Fashion Product Images dataset](https://huggingface.co/datasets/ashraq/fashion-product-images-small) · [OpenAI vision guide](https://developers.openai.com/api/docs/guides/images-vision)
