import json
import re
from typing import Dict, List, Tuple

import google.generativeai as genai
from PIL import Image
import io

from schema import HEADERS


class GeminiError(Exception):
    """Custom exception for Gemini API errors."""
    pass


def _build_prompt(
    sku: str,
    base_code: str,
    brand: str,
    lulu_ean: str,
    lulu_product_type: str,
) -> str:
    return (
        "You are a catalog attribute extraction engine for freshfood/department store products. "
        "Use the product images as the source of truth. Perform OCR and understanding in one step.\n\n"
        "Return ONLY a valid JSON object with exactly these keys:\n"
        + ", ".join(HEADERS)
        + "\n\n"
        "Rules:\n"
        "- Output machine-ready JSON only. No markdown, no code blocks.\n"
        "- If unknown, use an empty string.\n"
        "- Pass-through fields must match the provided inputs.\n"
        "- name = Brand + Product Type + Variant + Pack Size. Example: Britannia Chocolate Biscuits 200 g.\n"
        "- attributes__product_title = same as name but limited to 75 characters.\n"
        "- attributes__keywords = lowercase search words, comma separated. Example: chocolate biscuit, sweet snack.\n"
        "- Bullet points must start with the value itself, no marketing language.\n"
        "- attributes__product_description must be 150-200 words about product type, taste, usage, storage. "
        "No claims like best or premium.\n"
        "- attributes__pack_type examples: Pouch, Box, Bottle, Can.\n"
        "- attributes__product_form examples: Solid, Liquid, Powder, Paste.\n"
        "- attributes__storage_type examples: Ambient, Refrigerated, Frozen.\n"
        "- Compliance fields must be Yes/No when known.\n\n"
        "Pass-through inputs:\n"
        f"sku: {sku}\n"
        f"base_code: {base_code}\n"
        f"attributes__brand: {brand}\n"
        f"attributes__lulu_ean: {lulu_ean}\n"
        f"attributes__lulu_product_type: {lulu_product_type}\n"
    )


def _coerce_result(data: Dict[str, str]) -> Dict[str, str]:
    result = {key: "" for key in HEADERS}
    for key in HEADERS:
        if key in data and data[key] is not None:
            result[key] = str(data[key]).strip()
    return result


def _extract_json(raw_text: str) -> Dict[str, str]:
    # Remove markdown code blocks if present
    cleaned = re.sub(r'```json\s*|\s*```', '', raw_text)
    
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try to find JSON object in text
    match = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def extract_attributes(
    *,
    api_key: str,
    model: str,
    sku: str,
    base_code: str,
    brand: str,
    lulu_ean: str,
    lulu_product_type: str,
    images: List[Tuple[bytes, str]],
) -> Dict[str, str]:
    """Extract attributes from product images using Gemini API."""
    
    genai.configure(api_key=api_key)
    
    prompt = _build_prompt(sku, base_code, brand, lulu_ean, lulu_product_type)
    
    # Convert image bytes to PIL Images
    pil_images = []
    for image_bytes, filename in images:
        try:
            pil_image = Image.open(io.BytesIO(image_bytes))
            pil_images.append(pil_image)
        except Exception as e:
            raise GeminiError(f"Failed to load image {filename}: {e}")
    
    # Create model instance
    try:
        gemini_model = genai.GenerativeModel(model)
        
        # Build content: text + images
        content = [prompt] + pil_images
        
        # Generate response
        response = gemini_model.generate_content(
            content,
            generation_config=genai.GenerationConfig(
                temperature=0,
                max_output_tokens=8192,
            )
        )
        
        raw_text = response.text
        parsed = _extract_json(raw_text)
        return _coerce_result(parsed)
        
    except Exception as e:
        raise GeminiError(f"Gemini API error: {e}")
