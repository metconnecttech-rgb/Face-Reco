# main.py
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
from deepface import DeepFace
import shutil
import uuid
import os
import requests
import time

app = FastAPI()

UPLOAD_DIR = "temp_uploads"
EMPLOYEE_DIR = os.path.join(UPLOAD_DIR, "employees")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EMPLOYEE_DIR, exist_ok=True)

# Choose the "best" model in DeepFace family for accuracy:
# ArcFace is typically the most accurate option available in DeepFace wrappers.
MODEL_NAME = "ArcFace"

@app.on_event("startup")
async def preload_model():
    # Preload the ArcFace model to avoid first-request delay
    DeepFace.build_model(MODEL_NAME)


def download_and_cache_image(image_url: str, employee_id: str, force_refresh: bool = False):
    """
    Download and cache the employee image by employee_id.
    Returns the local file path.
    If cached and not force_refresh, returns the cached path.
    """
    # Use employee_id as filename (safe sanitized or map externally if ID contains odd chars)
    employee_img_path = os.path.join(EMPLOYEE_DIR, f"{employee_id}.jpg")

    if os.path.exists(employee_img_path) and not force_refresh:
        return employee_img_path

    # Download image
    resp = requests.get(image_url, stream=True, timeout=15)
    if resp.status_code != 200:
        raise Exception(f"Failed to download image: status {resp.status_code}")

    # Write to file (overwrite if exists)
    with open(employee_img_path, "wb") as out_f:
        shutil.copyfileobj(resp.raw, out_f)

    return employee_img_path


@app.post("/compare-faces/")
async def compare_faces(
    img: UploadFile,
    img_link: str = Form(...),
    employee_id: str = Form(...),
    force_refresh: str = Form("false")  # pass "true" to re-download cached cloud image
):
    """
    Expects multipart/form-data:
      - img: file (the captured/test image)
      - img_link: text (cloudinary link of reference image)
      - employee_id: text
      - force_refresh: optional text "true" to force re-download
    """
    try:
        # Save uploaded test image temporarily
        tmp_filename = f"{uuid.uuid4()}_{img.filename}"
        img_path = os.path.join(UPLOAD_DIR, tmp_filename)
        with open(img_path, "wb") as f:
            shutil.copyfileobj(img.file, f)

        # Determine if force refresh requested
        force = force_refresh.lower() in ("1", "true", "yes")

        # Download (or use cached) employee reference image
        employee_img_path = download_and_cache_image(img_link, employee_id, force_refresh=force)

        # Perform verification
        # You can set detector_backend="retinaface" or others if installed and desired.
        result = DeepFace.verify(
            img_path,
            employee_img_path,
            model_name=MODEL_NAME,
            enforce_detection=True
        )

        distance = result.get("distance")
        threshold = result.get("threshold")
        verified = result.get("verified")

        # similarity: best-effort human-readable percentage.
        # If threshold is meaningful use it; otherwise fall back to 1-distance.
        if threshold and threshold > 0:
            similarity = max(0.0, (1 - (distance / threshold)) * 100)
        else:
            # assume distance is normalized [0..1]
            similarity = max(0.0, (1 - distance) * 100)

        similarity = min(similarity, 100.0)

        # Determine cache freshness (days since file modification)
        cached = os.path.exists(employee_img_path)
        cached_days = None
        if cached:
            mtime = os.path.getmtime(employee_img_path)
            cached_days = (time.time() - mtime) / 86400.0

        # remove uploaded temp image
        if os.path.exists(img_path):
            os.remove(img_path)

        return JSONResponse({
            "employeeId": employee_id,
            "Match": bool(verified),
            "Similarity_Score": f"{similarity:.2f}%",
            "Distance": round(distance, 6) if isinstance(distance, (int, float)) else distance,
            "Threshold": round(threshold, 6) if isinstance(threshold, (int, float)) else threshold,
            "Cached_Image_Path": employee_img_path,
            "Cached": cached,
            "Cached_Age_Days": round(cached_days, 3) if cached_days is not None else None
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
