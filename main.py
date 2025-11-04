#!/usr/bin/env python
"""
receipt_parser_vt.py   (2025‑07‑30)

• Digital PDFs  ➜ text layer ➜ GPT‑4o‑mini → JSON
• Scanned PDFs  ➜ pages -> PNG → Vision‑Transformer OCR (docTR) ➜ GPT‑4o‑mini → JSON
• JPG / PNG     ➜ Vision‑Transformer OCR ➜ GPT‑4o‑mini → JSON
• Every processed page is saved as <stem>_page‑<n>.png and the JSON lists them.

DEPENDENCIES
pip install openai==1.* doctr[torch] PyMuPDF pdf2image pillow python-dotenv
sudo apt-get install poppler-utils      # Linux only, for pdf2image
"""

from __future__ import annotations
import os, sys, io, json, base64, pathlib, re
from typing import Dict, List, Any
import numpy as np  
import fitz                           # PyMuPDF
from pdf2image import convert_from_path
from PIL import Image, ImageOps
from doctr.models import ocr_predictor
import openai
from dotenv import load_dotenv, find_dotenv

# ───────────────────── CONFIG ───────────────────── #

load_dotenv(find_dotenv())
# Optional: confirm it loaded
print("OpenAI key loaded?", "Yes" if os.getenv("OPENAI_API_KEY") else "No")
openai.api_key = os.getenv("OPENAI_API_KEY")
print("API KEY:", os.getenv("OPENAI_API_KEY"))

MODEL_NAME = "gpt-4o"           # you have this
MAX_COMP_TOK = 2000

ocr_model = ocr_predictor(
    pretrained=True, assume_straight_pages=True
)  # docTR Vision‑Transformer OCR

# tool‑call schema (forces valid JSON)
TOOL_DEF = [{
    "type": "function",
    "function": {
        "name": "extract_receipt",
        "parameters": {
            "type": "object",
            "properties": {
                "supplier":  {"type":"string"},
                "buyer":     {"type":"string"},
                "purchase_order_number":{"type":"string"},
                "order_date":{"type":"string"},
                "due_date":  {"type":["string","null"]},
                "currency":  {"type":["string","null"]},
                "items": {
                    "type":"array",
                    "items":{
                        "type":"object",
                        "properties":{
                            "barcode":{"type":["string","null"]},
                            "item_number":{"type":["string","null"]},
                            "description":{"type":"string"},
                            "quantity":{"type":"number"},
                            "unit":{"type":["string","null"]},
                            "unit_price":{"type":["number","null"]},
                            "line_total":{"type":["number","null"]}
                        },
                        "required":["description","quantity"]
                    }
                },
                "sub_total":{"type":["number","null"]},
                "discount":{"type":["number","null"]},
                "tax":{"type":["number","null"]},
                "grand_total":{"type":["number","null"]},
                "page_images":{"type":"array","items":{"type":"string"}}
            },
            "required":["supplier","purchase_order_number","items","page_images"]
        }
    }
}]

PROMPT_HEAD = (
    "You are an expert at extracting structured item data from scanned purchase orders.\n\n"
    "The OCR text below contains tabular rows with columns such as:\n"
    "- BAR CODE (or Barcode)\n"
    "- SUPPLIER REF (or Supplier Reference)\n"
    "- FAM. (or Family / Family Code)\n"
    "- ITEM DESCRIPTION (or Description)\n"
    "- QTY (or Quantity)\n"
    "- UNIT PRICE (or Price per unit)\n"
    "- TOTAL (or Line Total)\n"
    "- VAT (optional)\n\n"
    "Each line in the table typically represents one item.\n"
    "Extract only valid item rows as a list of objects. For each item row, extract:\n\n"
    "- barcode: string or null\n"
    "- supplier_ref: string or null\n"
    "- family_code: string or null\n"
    "- description: string\n"
    "- quantity: number\n"
    "- unit_price: number or null\n"
    "- total: number or null\n\n"
    "Only extract rows that represent actual items with quantity > 0.\n"
    "Return null for any field that’s missing or not found.\n\n"
    "Now extract:\n\"\"\"\n"
)



# ───────────────────── UTILITIES ───────────────────── #

def save_page_png(img: Image.Image, stem: str, idx: int) -> str:
    img = ImageOps.exif_transpose(img)
    fname = f"{stem}_page-{idx+1}.png"
    img.save(fname)
    return fname

def pdf_has_text(path: str) -> bool:
    with fitz.open(path) as doc:
        return any(p.get_text().strip() for p in doc)

def clean(text: str) -> str:
    text = re.sub(r'\r', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

import numpy as np    # already imported earlier

def doctr_ocr(pil_img: Image.Image) -> str:
    """
    Run docTR OCR on a single PIL page and return plain text.
    Handles the 1.9+ export() structure.
    """
    img_arr = np.asarray(pil_img.convert("RGB"))
    result  = ocr_model([img_arr])               # list[ndarray]
    data    = result.export()                    # dict

    # docTR 1.9 structure: data["pages"][i]["blocks"][j]["lines"][k]["words"]
    lines_out = []
    for page in data.get("pages", []):
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                words = [w["value"] for w in line.get("words", [])]
                if words:
                    lines_out.append(" ".join(words))
        lines_out.append("")  # blank line between blocks/pages

    return "\n".join(lines_out).strip()


# ───────────────────── OPENAI WRAPPER ───────────────────── #

def call_gpt(text: str, page_imgs: List[str]) -> Dict[str, Any]:
    messages=[{"role":"user","content": f"{PROMPT_HEAD}\n\n{text}"}]
    resp = openai.chat.completions.create(
        model        = MODEL_NAME,
        messages     = messages,
        tools        = TOOL_DEF,
        tool_choice  = {"type":"function","function":{"name":"extract_receipt"}},
        max_completion_tokens = MAX_COMP_TOK
    )
    tool_call = resp.choices[0].message.tool_calls[0]
    args = tool_call.function.arguments
    if isinstance(args, str):  # older SDKs give str
        args = json.loads(args)
    args["page_images"] = page_imgs
    return args

# ───────────────────── MAIN PIPELINE ───────────────────── #

def process(path: str) -> Dict[str,Any]:
    p = pathlib.Path(path).expanduser().resolve()
    stem = p.with_suffix('').name
    ext = p.suffix.lower()

    page_imgs: List[str] = []

    if ext == ".pdf":
        if pdf_has_text(path):
            # extract text layer
            text = "\n".join(pg.get_text() for pg in fitz.open(path))
            # ALSO render each page to PNG for archive
            for i, img in enumerate(convert_from_path(path, dpi=200)):
                page_imgs.append(save_page_png(img, stem, i))
            return call_gpt(clean(text), page_imgs)
        else:
            # scanned PDF: OCR each page
            texts=[]
            for i, img in enumerate(convert_from_path(path, dpi=200)):
                page_imgs.append(save_page_png(img, stem, i))
                texts.append(doctr_ocr(img))
            return call_gpt(clean("\n\n".join(texts)), page_imgs)

    elif ext in {".jpg",".jpeg",".png",".tif",".tiff"}:
        img = Image.open(p)
        page_imgs.append(save_page_png(img, stem, 0))
        ocr_text = doctr_ocr(img)
        return call_gpt(clean(ocr_text), page_imgs)

    else:
        raise ValueError("Unsupported file type")

# ───────────────────── CLI ───────────────────── #

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python receipt_parser_vt.py <file.(pdf|jpg|png)>")

    src = sys.argv[1]
    data = process(src)
    out = pathlib.Path(src).with_suffix(".json")
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print("JSON saved ➜", out)
    print(json.dumps(data, indent=2, ensure_ascii=False))
