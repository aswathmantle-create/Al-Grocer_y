import io
import json
import os
import textwrap
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st
from PIL import Image

from config import GEMINI_API_KEY, GEMINI_MODEL, get_config, is_configured
from gemini_client import extract_attributes
from schema import FIELD_GROUPS, HEADERS

# Field descriptions for tooltips
FIELD_HELP = {
    "sku": "Stock Keeping Unit - unique product identifier",
    "base_code": "Base product code (without variant)",
    "attributes__lulu_ean": "EAN/barcode number",
    "attributes__brand": "Brand name as shown on packaging",
    "name": "Brand + Product Type + Variant + Pack Size",
    "attributes__product_title": "Same as name but max 75 characters",
    "attributes__keywords": "Lowercase search words, comma separated",
    "attributes__product_description": "150-200 words about product",
    "attributes__pack_type": "Pouch, Box, Bottle, Can, etc.",
    "attributes__pack_size": "Size of single pack (e.g., 200 g)",
    "attributes__unit_count": "Number of pieces (e.g., 12 biscuits)",
    "attributes__product_form": "Solid, Liquid, Powder, Paste",
    "attributes__net_weight": "Weight of edible product",
    "attributes__gross_weight": "Product + packaging weight",
    "attributes__storage_type": "Ambient, Refrigerated, Frozen",
    "attributes__halal": "Yes/No",
    "attributes__ingredients": "Full ingredient list from pack",
    "attributes__nutritional_info": "Per 100g nutrition table",
}




def _today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _timestamp_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M")


def _ensure_dirs(base_dir: str) -> Dict[str, str]:
    paths = {
        "base": base_dir,
        "json": os.path.join(base_dir, "json"),
        "csv": os.path.join(base_dir, "csv"),
        "logs": os.path.join(base_dir, "logs"),
    }
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
    return paths


def _init_log_path(base_dir: str) -> str:
    log_name = f"run_{_timestamp_str()}.log"
    return os.path.join(base_dir, "logs", log_name)


def _append_log(message: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {message}"
    st.session_state.logs.append(line)
    log_path = st.session_state.get("log_path")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _safe_filename(sku: str, base_code: str) -> str:
    key = sku.strip() or base_code.strip()
    if not key:
        key = f"unknown_{_timestamp_str()}"
    # Sanitize filename
    key = "".join(c if c.isalnum() or c in "-_" else "_" for c in key)
    return key


def _save_json_record(record: Dict[str, str], json_dir: str) -> str:
    filename = f"{_safe_filename(record.get('sku', ''), record.get('base_code', ''))}.json"
    path = os.path.join(json_dir, filename)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    return path


def _image_bytes_from_url(url: str) -> Tuple[bytes, str]:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    filename = url.split("?")[0].split("/")[-1] or "image"
    return response.content, filename


def _image_bytes_from_path(path: str) -> Tuple[bytes, str]:
    with open(path, "rb") as handle:
        return handle.read(), os.path.basename(path)


def _parse_image_refs(row: pd.Series) -> List[Tuple[bytes, str]]:
    images: List[Tuple[bytes, str]] = []
    path_value = str(row.get("image_paths", "") or "").strip()
    url_value = str(row.get("image_urls", "") or "").strip()

    def split_refs(value: str) -> List[str]:
        if not value:
            return []
        parts = [p.strip() for p in value.replace(";", ",").split(",")]
        return [p for p in parts if p]

    for path in split_refs(path_value):
        try:
            images.append(_image_bytes_from_path(path))
        except Exception as e:
            _append_log(f"Failed to load image from path {path}: {e}")

    for url in split_refs(url_value):
        try:
            images.append(_image_bytes_from_url(url))
        except Exception as e:
            _append_log(f"Failed to load image from URL {url}: {e}")

    for idx in range(1, 7):
        col = f"image_{idx}"
        if col in row and str(row[col]).strip():
            ref = str(row[col]).strip()
            try:
                if ref.startswith("http"):
                    images.append(_image_bytes_from_url(ref))
                else:
                    images.append(_image_bytes_from_path(ref))
            except Exception as e:
                _append_log(f"Failed to load image_{idx}: {e}")

    return images[:6]


def _normalize_record(record: Dict[str, str]) -> Dict[str, str]:
    normalized = {key: "" for key in HEADERS}
    for key in HEADERS:
        normalized[key] = str(record.get(key, "") or "").strip()
    return normalized


def _render_image_preview(images: List[Tuple[bytes, str]]) -> None:
    """Display image thumbnails before processing."""
    if not images:
        return
    st.write(f"**{len(images)} image(s) loaded:**")
    cols = st.columns(min(len(images), 6))
    for i, (img_bytes, filename) in enumerate(images[:6]):
        with cols[i]:
            try:
                img = Image.open(io.BytesIO(img_bytes))
                st.image(img, caption=filename[:20], width=100)
            except Exception:
                st.write(f"📷 {filename[:15]}")


def _render_editor(record: Dict[str, str], key_prefix: str = "") -> Dict[str, str]:
    edited = dict(record)
    for section, fields in FIELD_GROUPS.items():
        st.subheader(section)
        cols = st.columns(2) if section == "Compliance" else [st.container()]
        col_idx = 0
        for field in fields:
            value = edited.get(field, "")
            help_text = FIELD_HELP.get(field, "")
            container = cols[col_idx % len(cols)] if section == "Compliance" else cols[0]
            with container:
                if field in [
                    "attributes__product_description",
                    "attributes__ingredients",
                    "attributes__nutritional_info",
                ]:
                    edited[field] = st.text_area(
                        field, value=value, height=120, help=help_text,
                        key=f"{key_prefix}_{field}"
                    )
                elif field in [
                    "attributes__halal", "attributes__vegan", "attributes__vegetarian",
                    "attributes__kosher", "attributes__plant_based", "attributes__organic",
                    "attributes__non_gmo", "attributes__gluten_free", "attributes__lactose_free",
                    "attributes__sugar_free", "attributes__no_added_sugar",
                ]:
                    current = value.lower() if value else ""
                    options = ["", "Yes", "No"]
                    idx = 0
                    if current == "yes":
                        idx = 1
                    elif current == "no":
                        idx = 2
                    edited[field] = st.selectbox(
                        field, options, index=idx, help=help_text,
                        key=f"{key_prefix}_{field}"
                    )
                    col_idx += 1
                else:
                    edited[field] = st.text_input(
                        field, value=value, help=help_text,
                        key=f"{key_prefix}_{field}"
                    )
    return edited


def _render_all_fields(record: Dict[str, str]) -> None:
    df = pd.DataFrame(
        [{"field": key, "value": record.get(key, "")} for key in HEADERS]
    )
    st.dataframe(df, use_container_width=True, height=400)


def _process_single(
    *,
    inputs: Dict[str, str],
    images: List[Tuple[bytes, str]],
    json_dir: str,
    max_retries: int = 2,
) -> Dict[str, str]:
    sku_label = inputs.get('sku') or inputs.get('base_code') or 'unknown'
    _append_log(f"Processing SKU: {sku_label}")
    
    start_time = time.time()
    last_error: Optional[Exception] = None
    
    for attempt in range(max_retries + 1):
        try:
            record = extract_attributes(
                api_key=GEMINI_API_KEY,
                model=GEMINI_MODEL,
                sku=inputs.get("sku", ""),
                base_code=inputs.get("base_code", ""),
                brand=inputs.get("attributes__brand", ""),
                lulu_ean=inputs.get("attributes__lulu_ean", ""),
                lulu_product_type=inputs.get("attributes__lulu_product_type", ""),
                images=images,
            )
            break
        except requests.exceptions.RequestException as e:
            last_error = e
            if attempt < max_retries:
                _append_log(f"Retry {attempt + 1}/{max_retries} after error: {e}")
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                raise last_error
    
    elapsed = time.time() - start_time
    _append_log(f"API call completed in {elapsed:.1f}s")
    
    record = _normalize_record(record)
    # Ensure pass-through fields
    record["sku"] = inputs.get("sku", "")
    record["base_code"] = inputs.get("base_code", "")
    record["attributes__brand"] = inputs.get("attributes__brand", "")
    record["attributes__lulu_ean"] = inputs.get("attributes__lulu_ean", "")
    record["attributes__lulu_product_type"] = inputs.get("attributes__lulu_product_type", "")

    json_path = _save_json_record(record, json_dir)
    _append_log(f"Saved JSON: {json_path}")
    return record


def _export_csv(records: List[Dict[str, str]], csv_dir: str, attribute_set: str) -> Tuple[str, bytes]:
    df = pd.DataFrame(records)
    df = df.reindex(columns=HEADERS)
    filename = f"lulu_export_{attribute_set}_{_timestamp_str()}.csv"
    path = os.path.join(csv_dir, filename)
    df.to_csv(path, index=False)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return path, csv_bytes


def _load_batch_dataframe(uploaded_file, pasted_text: str) -> pd.DataFrame:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if pasted_text.strip():
        return pd.read_csv(io.StringIO(pasted_text))
    return pd.DataFrame()


def _init_session_state() -> None:
    """Initialize all session state variables."""
    defaults = {
        "logs": [],
        "records": [],
        "processing": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    st.set_page_config(
        page_title="Freshfood CMS Generator",
        page_icon="🛒",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    
    _init_session_state()
    
    # Sidebar for configuration
    with st.sidebar:
        st.title("⚙️ Configuration")
        
        # Show API status (read-only)
        st.subheader("Gemini API")
        cfg = get_config()
        if is_configured():
            st.success("✅ API configured")
            st.caption(f"Model: `{cfg['model']}`")
            st.caption(f"Key: `{cfg['api_key_preview']}`")
        else:
            st.error("❌ API key not set")
            st.caption("Set GEMINI_API_KEY in .env or environment")
        
        st.divider()
        st.subheader("Output Settings")
        attribute_set = st.text_input("Attribute set", value="freshfood")
        
        st.divider()
        if st.button("🗑️ Clear all records", type="secondary"):
            st.session_state.records = []
            st.session_state.logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] Cleared all records")
            st.rerun()
        
        st.caption(f"Records in session: {len(st.session_state.records)}")
    
    # Main content
    st.title("🛒 Freshfood CMS Template Generator")
    
    output_root = os.path.join("output", _today_str())
    paths = _ensure_dirs(output_root)

    if "log_path" not in st.session_state:
        st.session_state.log_path = _init_log_path(paths["base"])

    # Mode selection
    tab1, tab2, tab3 = st.tabs(["📦 Single Product", "📋 Batch Mode", "📝 Review & Export"])
    
    with tab1:
        st.subheader("Product Details")
        col1, col2 = st.columns(2)
        with col1:
            sku = st.text_input("SKU", help="Stock Keeping Unit")
            base_code = st.text_input("Base Code", help="Base product code")
            brand = st.text_input("Brand", help="Product brand name")
        with col2:
            lulu_ean = st.text_input("EAN", help="Barcode number")
            lulu_product_type = st.text_input("Product Type", help="Category/type")

        st.subheader("Product Images")
        uploaded_images = st.file_uploader(
            "Upload up to 6 images",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            help="Upload product images for OCR processing"
        )
        
        images = []
        if uploaded_images:
            for image in uploaded_images[:6]:
                images.append((image.getvalue(), image.name))
            _render_image_preview(images)

        col_btn1, col_btn2 = st.columns([1, 4])
        with col_btn1:
            process_btn = st.button("🚀 Process", type="primary", disabled=st.session_state.processing)
        
        if process_btn:
            if not is_configured():
                st.error("⚠️ API key not configured. Set GEMINI_API_KEY in .env file.")
            elif not images:
                st.error("⚠️ Please upload at least one image.")
            else:
                st.session_state.processing = True
                with st.spinner("🔄 Extracting attributes from images..."):
                    try:
                        record = _process_single(
                            inputs={
                                "sku": sku,
                                "base_code": base_code,
                                "attributes__brand": brand,
                                "attributes__lulu_ean": lulu_ean,
                                "attributes__lulu_product_type": lulu_product_type,
                            },
                            images=images,
                            json_dir=paths["json"],
                        )
                        st.session_state.records.append(record)
                        st.success("✅ Extraction complete! Go to Review & Export tab.")
                    except Exception as exc:
                        _append_log(f"Error: {exc}")
                        st.error(f"❌ Failed to process: {exc}")
                    finally:
                        st.session_state.processing = False

    with tab2:
        st.subheader("Batch Processing")
        st.info(
            textwrap.dedent(
                """
                **Expected CSV columns:**
                - `sku`, `base_code`, `attributes__brand`, `attributes__lulu_ean`, `attributes__lulu_product_type`
                - `image_paths` (comma-separated local paths) OR `image_urls` (comma-separated URLs)
                - Optional: `image_1` to `image_6` columns
                """
            ).strip()
        )
        
        uploaded_csv = st.file_uploader("Upload CSV", type=["csv"])
        pasted_csv = st.text_area("Or paste CSV text", height=150)
        
        df = _load_batch_dataframe(uploaded_csv, pasted_csv)
        if not df.empty:
            st.write(f"**Rows loaded:** {len(df)}")
            st.dataframe(df.head(5), use_container_width=True)

        if st.button("🚀 Run Batch", type="primary"):
            if df.empty:
                st.error("⚠️ Provide a CSV or pasted rows first.")
            elif not is_configured():
                st.error("⚠️ API key not configured. Set GEMINI_API_KEY in .env file.")
            else:
                progress = st.progress(0)
                status = st.empty()
                errors = []
                
                for idx, row in df.iterrows():
                    status.text(f"Processing row {idx + 1}/{len(df)}...")
                    try:
                        images = _parse_image_refs(row)
                        if not images:
                            raise ValueError("No images found")
                        record = _process_single(
                            inputs={
                                "sku": str(row.get("sku", "") or "").strip(),
                                "base_code": str(row.get("base_code", "") or "").strip(),
                                "attributes__brand": str(row.get("attributes__brand", "") or "").strip(),
                                "attributes__lulu_ean": str(row.get("attributes__lulu_ean", "") or "").strip(),
                                "attributes__lulu_product_type": str(row.get("attributes__lulu_product_type", "") or "").strip(),
                            },
                            images=images,
                            json_dir=paths["json"],
                        )
                        st.session_state.records.append(record)
                    except Exception as exc:
                        errors.append(f"Row {idx + 1}: {exc}")
                        _append_log(f"Batch row {idx} error: {exc}")
                    progress.progress((idx + 1) / len(df))
                
                status.empty()
                if errors:
                    st.warning(f"⚠️ Completed with {len(errors)} error(s)")
                    with st.expander("Show errors"):
                        for err in errors:
                            st.text(err)
                else:
                    st.success("✅ Batch processing complete!")

    with tab3:
        st.subheader("Review and Edit")
        
        if not st.session_state.records:
            st.info("📭 No records yet. Process some products first.")
        else:
            col1, col2 = st.columns([3, 1])
            with col1:
                record_labels = [
                    f"{i+1}. {r.get('sku') or r.get('base_code') or 'unknown'}"
                    for i, r in enumerate(st.session_state.records)
                ]
                selected = st.selectbox("Select record", list(range(len(record_labels))),
                                       format_func=lambda x: record_labels[x])
            with col2:
                if st.button("🗑️ Delete selected"):
                    st.session_state.records.pop(selected)
                    _append_log(f"Deleted record {selected + 1}")
                    st.rerun()
            
            record = st.session_state.records[selected]

            view_mode = st.radio("View", ["Form Editor", "Table View"], horizontal=True)
            
            if view_mode == "Table View":
                _render_all_fields(record)
            else:
                with st.form("editor_form"):
                    edited = _render_editor(record, key_prefix=f"edit_{selected}")
                    col1, col2 = st.columns(2)
                    with col1:
                        save_clicked = st.form_submit_button("💾 Save Changes", type="primary")
                    
                if save_clicked:
                    edited = _normalize_record(edited)
                    st.session_state.records[selected] = edited
                    json_path = _save_json_record(edited, paths["json"])
                    _append_log(f"Updated JSON: {json_path}")
                    st.success("✅ Saved changes.")

            st.divider()
            st.subheader("Export")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📥 Export CSV", type="primary"):
                    csv_path, csv_bytes = _export_csv(st.session_state.records, paths["csv"], attribute_set)
                    _append_log(f"Exported CSV: {csv_path}")
                    st.success(f"✅ CSV exported: {csv_path}")
                    st.download_button(
                        "⬇️ Download CSV",
                        csv_bytes,
                        file_name=os.path.basename(csv_path),
                        mime="text/csv"
                    )
            with col2:
                # Download current record as JSON
                record_json = json.dumps(record, indent=2, ensure_ascii=False)
                st.download_button(
                    "⬇️ Download JSON",
                    record_json,
                    file_name=f"{_safe_filename(record.get('sku', ''), record.get('base_code', ''))}.json",
                    mime="application/json"
                )

    # Console at bottom
    st.divider()
    with st.expander("📋 Console Log", expanded=False):
        log_text = "\n".join(st.session_state.logs[-100:])  # Last 100 lines
        st.text_area("Log", value=log_text, height=200, disabled=True)
        if st.button("🔄 Refresh log"):
            st.rerun()


if __name__ == "__main__":
    main()
