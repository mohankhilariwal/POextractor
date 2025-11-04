import os
import re
import pdfplumber
import pandas as pd
from PIL import Image
import pytesseract
import io

def detect_flexible_header(text):
    # List of keywords commonly found in item tables
    keywords = [
        'item', 'article', 'supplier', 'brand', 'description', 'barcode', 'qty', 'quantity', 'uom',
        'gross', 'net', 'total', 'price', 'amount', 'value', 'pack', 'offer', 'unit'
    ]
    best_score = 0
    best_line = None
    for line in text.splitlines():
        score = sum(1 for kw in keywords if re.search(rf'\b{kw}\b', line, re.IGNORECASE))
        if score > best_score:
            best_score = score
            best_line = line.strip()
    # Require at least 2 keyword matches to consider as header
    if best_score >= 2:
        return best_line
    return None

def extract_text_with_ocr(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            if page.images:
                pil_img = page.to_image(resolution=300).original
            else:
                pil_img = page.to_image(resolution=300).original
            ocr_text = pytesseract.image_to_string(pil_img)
            text += ocr_text + "\n"
    return text

def extract_invoice_data_dynamic(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        text = "\n".join(page.extract_text() for page in pdf.pages if page.extract_text())
    # Fallback to OCR if no text extracted
    if not text.strip():
        print(f"No text found in {pdf_path}, using OCR...")
        text = extract_text_with_ocr(pdf_path)

    # Flexible header detection
    header_line = detect_flexible_header(text)
    if not header_line:
        raise ValueError(f"No item table header found in {pdf_path}")

    # Get column names from header
    columns = re.split(r'\s{2,}|\s/\s|\s+', header_line)
    columns = [col for col in columns if col]  # Remove empty

    # Find the start of the item table
    item_table_start = text.find(header_line)
    items_text = text[item_table_start + len(header_line):]

    # Extract item lines (lines starting with 4+ digits)
    item_lines = re.findall(r'(?m)^(\d{4,} .+)', items_text)
    data_rows = []
    for line in item_lines:
        # Split by whitespace, but keep the number of splits to the number of columns - 1
        parts = re.split(r'\s+', line.strip(), maxsplit=len(columns)-1)
        row = {}
        for i, col in enumerate(columns):
            row[col] = parts[i] if i < len(parts) else ''
        data_rows.append(row)
    return columns, data_rows

def main():
    data_folder = 'data'
    for fname in os.listdir(data_folder):
        if fname.lower().endswith('.pdf'):
            pdf_path = os.path.join(data_folder, fname)
            print(f'Extracting from {pdf_path}...')
            try:
                columns, rows = extract_invoice_data_dynamic(pdf_path)
                df = pd.DataFrame(rows, columns=columns)
                out_csv = os.path.splitext(fname)[0] + '.csv'
                df.to_csv(out_csv, index=False)
                print(f'Saved: {out_csv}')
            except Exception as e:
                print(f'Error processing {fname}: {e}')
    print('Extraction complete. One CSV per invoice.')

if __name__ == '__main__':
    main() 