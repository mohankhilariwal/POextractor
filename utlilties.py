#utilities.py
import shutil
import os

def cleanup_temp_files(temp_dirs=["temp_images", "output_images", "temp_texts", "temp_pages"]):
    """
    Remove temporary folders used during processing.
    Can be extended to clean other known paths.
    """
    for dir_path in temp_dirs:
        if os.path.exists(dir_path):
            try:
                shutil.rmtree(dir_path)
                print(f"[Cleanup] Removed temporary directory: {dir_path}")
            except Exception as e:
                print(f"[Cleanup Warning] Could not delete {dir_path}: {e}")
