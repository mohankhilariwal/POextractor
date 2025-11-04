# api_main.py

import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pathlib import Path
import shutil
import uuid
import os
from auto_parser import process_file
from config import get_active_prompt

app = FastAPI(title="Document Parser API", version="1.0")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.post("/parse")
async def parse_document(file: UploadFile = File(...)):
    try:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in [".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff"]:
            raise HTTPException(status_code=400, detail="Unsupported file type.")

        # Save uploaded file to disk
        file_id = f"{uuid.uuid4()}{suffix}"
        file_path = UPLOAD_DIR / file_id
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Process file
        result = process_file(str(file_path))
        return JSONResponse(content=result)

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/")
def root():
    return {"status": "Document Parser API is running"}

if __name__ == "__main__":
    uvicorn.run("api_main:app", host="0.0.0.0", port=8000, reload=True)
