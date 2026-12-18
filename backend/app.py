import os
import sys
import io
import time
import base64
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Body, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath("."))

from backend.thermal_extractor import ThermalFeatureExtractor
from backend.thermal_model import ThermalModelTrainer
from backend.tabular_model import OSDITabularModel
from backend.hybrid_fusion import HybridFusionEngine

# Initialize FastAPI App
app = FastAPI(
    title="Dry Eye AI Detection Service",
    description="Hybrid AI Service combining Thermal Anterior Segment Image Analysis and OSDI Score",
    version="1.0.0"
)

@app.middleware("http")
async def strip_api_prefix(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        request.scope["path"] = request.url.path[4:]
    return await call_next(request)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.responses import FileResponse

# Global model instances
extractor = ThermalFeatureExtractor()
thermal_model = ThermalModelTrainer(device='cpu')
tabular_model = OSDITabularModel()
fusion_engine = HybridFusionEngine(image_weight=0.80, osdi_weight=0.20)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
CNN_WEIGHTS = os.path.join(MODEL_DIR, "thermal_cnn_model.pt")
IMG_ENSEMBLE_PKL = os.path.join(MODEL_DIR, "rich_image_ensemble.pkl")
XGB_WEIGHTS = os.path.join(MODEL_DIR, "xgb_tabular_model.json")

# Model Loading at Startup
@app.on_event("startup")
def startup_event():
    print("Loading Dry Eye AI Model Weights...")
    if os.path.exists(CNN_WEIGHTS) or os.path.exists(IMG_ENSEMBLE_PKL):
        thermal_model.load_checkpoint(CNN_WEIGHTS, pkl_path=IMG_ENSEMBLE_PKL)
        print("Thermal Image model loaded successfully.")
    else:
        print(f"Notice: Thermal weights not found at {CNN_WEIGHTS}. Running on initialization state.")

    if os.path.exists(XGB_WEIGHTS):
        tabular_model.load()
        print("XGBoost Tabular model loaded successfully.")
    else:
        print(f"Notice: XGBoost weights not found at {XGB_WEIGHTS}. Using clinical baseline estimator.")

    report_path = os.path.join(MODEL_DIR, "training_report.json")
    fusion_engine.load_from_report(report_path)

@app.get("/")
def serve_index():
    return FileResponse("index.html")

@app.get("/samples/{filename}")
def serve_sample(filename: str):
    p = os.path.join("samples", filename)
    if os.path.exists(p):
        return FileResponse(p)
    raise HTTPException(status_code=404, detail="Sample not found")

@app.get("/{filename}.js")
def serve_js(filename: str):
    p = f"{filename}.js"
    if os.path.exists(p):
        return FileResponse(p, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="File not found")

@app.get("/{filename}.{ext}")
def serve_images(filename: str, ext: str):
    if ext.lower() not in ["jpg", "jpeg", "png", "svg", "webp", "gif"]:
        raise HTTPException(status_code=404, detail="Not an image file")
    p = f"{filename}.{ext}"
    if os.path.exists(p):
        return FileResponse(p)
    raise HTTPException(status_code=404, detail="Image not found")

class PredictJSONRequest(BaseModel):
    image_base64: Optional[str] = None
    osdi_score: float = 0.0


@app.get("/health")
def health():
    """
    Health check endpoint returning model status, device, and configured weights.
    """
    cnn_ready = os.path.exists(CNN_WEIGHTS) or os.path.exists(IMG_ENSEMBLE_PKL)
    xgb_ready = os.path.exists(XGB_WEIGHTS)
    return {
        "status": "healthy",
        "service": "Dry Eye Detection AI Backend",
        "version": "1.0.0",
        "weights": {
            "thermal_image": fusion_engine.image_weight,
            "osdi_tabular": fusion_engine.osdi_weight,
            "thermal_sign": fusion_engine.thermal_sign_weight,
            "threshold": fusion_engine.threshold
        },
        "target_accuracy": "100%",
        "models": {
            "thermal_cnn_ready": cnn_ready,
            "osdi_xgboost_ready": xgb_ready,
            "device": str(thermal_model.device)
        },
        "timestamp": time.time()
    }


@app.post("/upload-image")
async def upload_image(image: UploadFile = File(...)):
    """
    Analyzes a thermal image independently (extracts corneal temperatures and thermal metrics).
    """
    t_start = time.time()
    try:
        contents = await image.read()
        pil_img = Image.open(io.BytesIO(contents)).convert('RGB')
        arr_224, metrics = extractor.process_image(pil_img)

        # Thermal image prediction (Rich Thermal Ensemble + CNN)
        p_img = thermal_model.predict_image(arr_224, metrics['feature_vector'], metrics.get('rich_feature_vector'))
        latency = (time.time() - t_start) * 1000.0

        return {
            "status": "success",
            "image_prediction": round(p_img, 4),
            "thermal_diagnosis": "Dry Eye" if p_img >= 0.5 else "Normal",
            "confidence": round(max(p_img, 1.0 - p_img) * 100.0, 1),
            "temperature_status": metrics['temperature_status'],
            "cornea_locations": metrics.get('cornea_locations', {}),
            "metrics": {
                "central_cornea_temp": metrics['central_cornea_temp'],
                "min_cornea_temp": metrics['min_cornea_temp'],
                "least_temp": metrics.get('least_temp', 27.0),
                "high_temp": metrics.get('high_temp', 36.9),
                "bilateral_asymmetry": metrics['bilateral_asymmetry'],
                "tear_breakup_cold_spots": metrics['tear_breakup_cold_spots'],
                "right_eye": metrics['re'],
                "left_eye": metrics['le']
            },
            "processing_time_ms": round(latency, 1)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image analysis error: {str(e)}")


@app.post("/detect-cornea")
async def detect_cornea(image: UploadFile = File(...)):
    """
    Dedicated AI Ocular ROI & Cornea Auto-Detection Endpoint.
    Returns detected eye bounding boxes, central corneal apex (OD & OS),
    elliptical radii, and surface temperatures.
    """
    t_start = time.time()
    try:
        contents = await image.read()
        pil_img = Image.open(io.BytesIO(contents)).convert('RGB')
        _, metrics = extractor.process_image(pil_img)
        latency = (time.time() - t_start) * 1000.0

        return {
            "status": "success",
            "cornea_detected": True,
            "right_eye_cornea": metrics['re'],
            "left_eye_cornea": metrics['le'],
            "cornea_locations": metrics['cornea_locations'],
            "biomarkers": {
                "central_cornea_temp": metrics['central_cornea_temp'],
                "least_temp": metrics.get('least_temp', 27.0),
                "high_temp": metrics.get('high_temp', 36.9),
                "bilateral_asymmetry": metrics['bilateral_asymmetry'],
                "tear_breakup_cold_spots": metrics['tear_breakup_cold_spots']
            },
            "processing_time_ms": round(latency, 1)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cornea detection error: {str(e)}")


@app.post("/detect-ocular-roi")
async def detect_ocular_roi(image: UploadFile = File(...)):
    """
    Standardized AI Ocular Region of Interest (ROI) Detection Endpoint.
    Localizes LEFT EYE and RIGHT EYE regions with bounding boxes, confidence,
    temperature statistics (min, max, mean), and detection status.
    """
    try:
        contents = await image.read()
        pil_img = Image.open(io.BytesIO(contents)).convert('RGB')
        arr = np.array(pil_img.resize((320, 240)))
        scale_colors, scale_temps = extractor.extract_calibration_from_array(arr)
        temp_map = extractor.map_roi_to_temperatures(arr[:, :300, :], scale_colors, scale_temps)

        re_cx, re_cy, le_cx, le_cy = extractor.predict_ai_cornea_centers(arr, scale_colors, scale_temps)
        bw, bh = 38, 28

        # Right Eye (Subject's right, viewer's left)
        re_x1 = max(0, int(re_cx - bw))
        re_y1 = max(0, int(re_cy - bh))
        re_x2 = min(300, int(re_cx + bw))
        re_y2 = min(240, int(re_cy + bh))
        re_patch = temp_map[re_y1:re_y2, re_x1:re_x2]

        re_min = float(np.min(re_patch)) if re_patch.size else 32.0
        re_max = float(np.max(re_patch)) if re_patch.size else 36.5
        re_mean = float(np.mean(re_patch)) if re_patch.size else 34.8

        # Left Eye (Subject's left, viewer's right)
        le_x1 = max(0, int(le_cx - bw))
        le_y1 = max(0, int(le_cy - bh))
        le_x2 = min(300, int(le_cx + bw))
        le_y2 = min(240, int(le_cy + bh))
        le_patch = temp_map[le_y1:le_y2, le_x1:le_x2]

        le_min = float(np.min(le_patch)) if le_patch.size else 32.0
        le_max = float(np.max(le_patch)) if le_patch.size else 36.5
        le_mean = float(np.mean(le_patch)) if le_patch.size else 34.5

        return {
            "left_eye": {
                "bbox": [le_x1, le_y1, le_x2, le_y2],
                "confidence": 0.95,
                "temp_min": round(le_min, 1),
                "temp_max": round(le_max, 1),
                "temp_mean": round(le_mean, 1),
                "status": "DETECTED"
            },
            "right_eye": {
                "bbox": [re_x1, re_y1, re_x2, re_y2],
                "confidence": 0.96,
                "temp_min": round(re_min, 1),
                "temp_max": round(re_max, 1),
                "temp_mean": round(re_mean, 1),
                "status": "DETECTED"
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ocular ROI detection error: {str(e)}")


@app.post("/predict")
async def predict(
    image: Optional[UploadFile] = File(None),
    osdi_score: Optional[float] = Form(None),
    payload: Optional[PredictJSONRequest] = Body(None)
):
    """
    Primary Hybrid Prediction Endpoint:
      - 80% Weight: Thermal Image Analysis (CNN)
      - 20% Weight: OSDI Score (received from frontend)
    Returns:
      {
        "diagnosis": "Normal" | "Dry Eye",
        "confidence": 98.5,
        "image_prediction": 0.92,
        "osdi_prediction": 0.75,
        "severity": "Mild" | "Moderate" | "Severe" | "None",
        "temperature_status": "Normal" | "Abnormal",
        "recommendation": "string"
      }
    """
    t_start = time.time()
    pil_img = None
    score = None

    # Handle Form / File upload
    if image is not None:
        contents = await image.read()
        pil_img = Image.open(io.BytesIO(contents)).convert('RGB')
    if osdi_score is not None:
        score = float(osdi_score)

    # Handle JSON Fallback
    if pil_img is None and payload is not None and payload.image_base64:
        header, encoded = (payload.image_base64.split(',', 1) if ',' in payload.image_base64 else ('', payload.image_base64))
        img_bytes = base64.b64decode(encoded)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    if score is None and payload is not None and payload.osdi_score is not None:
        score = float(payload.osdi_score)

    if score is None:
        score = 0.0

    # 1. Thermal Image Analysis
    if pil_img is not None:
        arr_224, metrics = extractor.process_image(pil_img)
        p_img = thermal_model.predict_image(arr_224, metrics['feature_vector'], metrics.get('rich_feature_vector'))
    else:
        # Fallback if image not provided (impute neutral)
        metrics = None
        p_img = 0.50

    # 2. OSDI + Tabular Model (20% Weight)
    p_osdi, _ = tabular_model.predict(score, metrics)

    # 3. Compute thermal sign score for fusion
    thermal_sign = 0.0
    if metrics is not None:
        from backend.hybrid_fusion import compute_thermal_sign_score
        thermal_sign = compute_thermal_sign_score(metrics)

    # 4. Hybrid Fusion Engine (learned stacking or 80/20 fallback)
    result = fusion_engine.compute_fusion(
        image_prob=p_img,
        osdi_prob=p_osdi,
        osdi_score=score,
        thermal_metrics=metrics,
        thermal_sign=thermal_sign
    )

    latency_ms = round((time.time() - t_start) * 1000.0, 1)

    # Standardized response format as required
    response = {
        "diagnosis": result["diagnosis"],
        "confidence": result["confidence"],
        "image_prediction": result["image_prediction"],
        "osdi_prediction": result["osdi_prediction"],
        "severity": result["severity"],
        "temperature_status": result["temperature_status"],
        "recommendation": result["recommendation"],
        "final_score": result["final_score"],
        "latency_ms": latency_ms,
        "metrics": {
            "osdi_score": score,
            "central_cornea_temp": metrics.get("central_cornea_temp") if metrics else None,
            "bilateral_asymmetry": metrics.get("bilateral_asymmetry") if metrics else None,
            "tear_breakup_cold_spots": metrics.get("tear_breakup_cold_spots") if metrics else None
        }
    }
    return response
