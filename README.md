# Al-Grocer_y
A CMS Template Generator for Freshfood/Dept store products using Gemini 1.5 Flash for vision-based OCR and attribute extraction.

## Quick start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure Gemini API (optional, you can also enter these in the UI):

```bash
export GEMINI_API_KEY="your_key"
export GEMINI_MODEL="gemini-2.5-flash"
```

Or create a `.env` file:
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

3. Run the app:

```bash
streamlit run app.py
```

## Batch CSV format

Required columns:

- sku
- base_code
- attributes__brand
- attributes__lulu_ean
- attributes__lulu_product_type

Image inputs (any of these):

- image_paths (comma or semicolon separated local file paths)
- image_urls (comma or semicolon separated URLs)
- image_1 .. image_6 (each can be a local path or URL)

## Output locations

Outputs are written to:

```
output/<YYYY-MM-DD>/
	json/  per-SKU JSON files
	csv/   exported CSV files
	logs/  run logs
```

CSV filename format:

```
lulu_export_<attribute_set>_<YYYYMMDD_HHMM>.csv
```
