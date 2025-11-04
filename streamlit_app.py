# streamlit_app.py

import streamlit as st
import requests
import json
import pandas as pd
from io import StringIO

API_URL = "http://localhost:8000/parse"

st.set_page_config(page_title="Document Parser", layout="centered")
st.title("Intelligent Document Parser")

st.markdown("Upload a scanned invoice or PDF. The backend will detect the type, extract structured data, and display the result.")

uploaded_file = st.file_uploader("Upload a file (.pdf, .jpg, .jpeg, .png, .tif)", type=["pdf", "jpg", "jpeg", "png", "tif", "tiff"])

def flatten_and_convert_to_csv(json_data):
    records = []

    def to_str(value):
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    if "items" in json_data:
        for item in json_data["items"]:
            row = {**{k: to_str(v) for k, v in json_data.items() if k not in ["items", "page_images", "cost_info"]},
                   **{f"item_{k}": to_str(v) for k, v in item.items()}}
            records.append(row)

    elif "outputs" in json_data:
        for page in json_data["outputs"]:
            if isinstance(page, dict) and "Items" in page:
                for item in page["Items"]:
                    row = {**{k: to_str(v) for k, v in page.items() if k != "Items"},
                           **{f"item_{k}": to_str(v) for k, v in item.items()}}
                    records.append(row)

    if records:
        df = pd.DataFrame(records, dtype=str)
        return df.to_csv(index=False)
    return ""

if uploaded_file is not None:
    with st.spinner("⏳ Uploading and parsing..."):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        response = requests.post(API_URL, files=files)

        if response.status_code == 200:
            result = response.json()
            st.success("Extraction Complete")
            st.json(result)

            # JSON download
            json_str = json.dumps(result, indent=2)
            st.download_button(
                "Download JSON",
                data=json_str,
                file_name="extracted_data.json",
                mime="application/json"
            )

            # CSV download
            csv_data = flatten_and_convert_to_csv(result)
            if csv_data:
                st.download_button(
                    "Download CSV",
                    data=csv_data,
                    file_name="extracted_full_data.csv",
                    mime="text/csv"
                )
            else:
                st.info("No structured items found to convert.")
        else:
            st.error(f"Error {response.status_code}: {response.text}")
