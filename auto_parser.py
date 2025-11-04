# auto_parser.py

import os, sys, io, json, base64, pathlib, re
from typing import List, Dict, Any
from PIL import Image, ImageOps
from doctr.models import ocr_predictor
from pdf2image import convert_from_path
import fitz  # PyMuPDF
import numpy as np
import openai
from dotenv import load_dotenv, find_dotenv
from config import get_active_prompt
from utlities import cleanup_temp_files

# ───────────── CONFIG ─────────────
load_dotenv(find_dotenv())
openai.api_key = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-4o"
MAX_COMP_TOK = 2000

ocr_model = ocr_predictor(pretrained=True, assume_straight_pages=True)

# ───────────── PROMPT & TOOL DEF ─────────────

PROMPT_HEAD, TOOL_DEF = get_active_prompt("al_meera_po_template")

# ───────────── UTILS ─────────────

def calculate_openai_cost(response, model='gpt-4o'):
    pricing = {
        'gpt-3.5-turbo': {'prompt': 0.0005, 'completion': 0.0015},
        'gpt-4': {'prompt': 0.03, 'completion': 0.06},
        'gpt-4-turbo': {'prompt': 0.01, 'completion': 0.03},
        'gpt-4o': {'prompt': 0.01, 'completion': 0.03}
    }
    usage = response.usage
    pt = usage.prompt_tokens if usage else 0
    ct = usage.completion_tokens if usage else 0
    total = usage.total_tokens if usage else 0
    model_pricing = pricing.get(model, {'prompt': 0.0, 'completion': 0.0})
    cost = (pt / 1000) * model_pricing['prompt'] + (ct / 1000) * model_pricing['completion']
    return {'model': model, 'prompt_tokens': pt, 'completion_tokens': ct, 'total_tokens': total, 'cost_usd': round(cost, 6)}

def clean(text: str) -> str:
    return re.sub(r'\n{3,}', '\n\n', re.sub(r'[ \t]+', ' ', text.replace('\r', ''))).strip()

def pdf_has_text(path: str) -> bool:
    with fitz.open(path) as doc:
        return any(p.get_text().strip() for p in doc)

def doctr_ocr(pil_img: Image.Image) -> str:
    img_arr = np.asarray(pil_img.convert("RGB"))
    result = ocr_model([img_arr]).export()
    lines_out = []
    for page in result.get("pages", []):
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                words = [w["value"] for w in line.get("words", [])]
                if words:
                    lines_out.append(" ".join(words))
            lines_out.append("")
    return "\n".join(lines_out).strip()

def save_page_png(img: Image.Image, stem: str, idx: int) -> str:
    img = ImageOps.exif_transpose(img)
    fname = f"{stem}_page-{idx+1}.png"
    img.save(fname)
    return fname

def split_pdf_to_images(pdf_path: str, output_dir: str, dpi=300) -> List[str]:
    os.makedirs(output_dir, exist_ok=True)
    images = convert_from_path(pdf_path, dpi=dpi)
    output_files = []
    for i, img in enumerate(images):
        fname = os.path.join(output_dir, f"{pathlib.Path(pdf_path).stem}_page_{i+1:03}.jpg")
        img.save(fname, "JPEG")
        output_files.append(fname)
    return output_files

def call_gpt_vision(img_path: str) -> Dict[str, Any]:
    with open(img_path, "rb") as f:
        b64_img = base64.b64encode(f.read()).decode("utf-8")

    img_dict = {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{b64_img}"
        }
    }

    vision_prompt = {
        "type": "text",
        "text": (
            "This is a scanned page of a purchase order or invoice. "
            "Extract structured data as JSON including:\n"
            "- Supplier\n- Buyer\n- PO number\n- Date\n"
            "- Items with description, quantity, price\n\n"
            "Return null for anything missing."
        )
    }

    msg = [{"role": "user", "content": [vision_prompt, img_dict]}]

    resp = openai.chat.completions.create(
        model=MODEL_NAME,
        messages=msg,
        max_tokens=MAX_COMP_TOK,
        temperature=0.2
    )

    cost_info = calculate_openai_cost(resp, MODEL_NAME)
    content = resp.choices[0].message.content.strip()
    try:
        cleaned = re.sub(r"^```json\n|```$", "", content.strip(), flags=re.MULTILINE)
        json_out = json.loads(cleaned)
        json_out["cost_info"] = cost_info
        return json_out
    except Exception as e:
        return {
            "error": "Could not parse GPT-4o vision output",
            "raw": content,
            "exception": str(e)
        }

def call_gpt(text: str, page_imgs: List[str]) -> Dict[str, Any]:
    resp = openai.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": f"{PROMPT_HEAD}\n\n{text}"}],
        tools=TOOL_DEF,
        tool_choice={"type": "function", "function": {"name": "extract_receipt"}},
        max_tokens=MAX_COMP_TOK
    )
    cost_info = calculate_openai_cost(resp, MODEL_NAME)
    args = resp.choices[0].message.tool_calls[0].function.arguments
    args = json.loads(args) if isinstance(args, str) else args
    args["page_images"] = page_imgs
    args["cost_info"] = cost_info
    return args

# ───────────── MAIN ─────────────

def process_file(path: str) -> Dict[str, Any]:
    try:
        p = pathlib.Path(path).expanduser().resolve()
        stem = p.with_suffix('').name
        ext = p.suffix.lower()
        page_imgs = []

        if ext == ".pdf":
            if pdf_has_text(path):
                print(" Detected text-based PDF")
                text = "\n".join(pg.get_text() for pg in fitz.open(path))
                for i, img in enumerate(convert_from_path(path, dpi=200)):
                    page_imgs.append(save_page_png(img, stem, i))
                return call_gpt(clean(text), page_imgs)
            else:
                print("📷 Detected scanned PDF")
                temp_dir = f"scanned_pages_{stem}"
                page_imgs = split_pdf_to_images(path, temp_dir, dpi=300)
                vision_outputs = []
                for img_path in page_imgs:
                    print(f"🧠 Vision OCR on {img_path}")
                    data = call_gpt_vision(img_path)
                    out_path = pathlib.Path(img_path).with_suffix(".json")
                    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
                    vision_outputs.append(data)
                    print(" Per-page JSON saved:", out_path)
                return {"pages_processed": len(page_imgs), "outputs": vision_outputs}

        elif ext in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            print(" Detected image file")
            img = Image.open(p)
            page_imgs.append(save_page_png(img, stem, 0))
            ocr_text = doctr_ocr(img)
            return call_gpt(clean(ocr_text), page_imgs)

        else:
            raise ValueError(f"Unsupported file type: {ext}")

    except Exception as e:
        print(f"Error during parsing: {e}")
        raise e
    finally:
        cleanup_temp_files()
    # ───────────── CLI ─────────────
    if __name__ == "__main__":
        if len(sys.argv) != 2:
            sys.exit("Usage: python auto_parser.py <file.(pdf|jpg|png|tif)>")

        src = sys.argv[1]
        data = process_file(src)
        out = pathlib.Path(src).with_suffix(".json")
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        print(" JSON saved:", out)
        print(json.dumps(data, indent=2, ensure_ascii=False))

        if "cost_info" in data:
            print("\n💰 OpenAI API Cost Summary:")
            for k, v in data["cost_info"].items():
                print(f"{k}: {v}")
    

