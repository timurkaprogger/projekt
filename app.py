# app.py
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image
import io, glob, os

def find_weight():
    cands = sorted(glob.glob("runs/detect/**/weights/*.pt", recursive=True), key=os.path.getmtime)
    # prefer best.pt, then last.pt, then newest
    for name in ("best.pt","last.pt"):
        for p in reversed(cands):
            if p.endswith(name):
                return p
    return cands[-1] if cands else None

weight = find_weight()
if weight:
    model_path = weight
else:
    model_path = "yolov8n.pt"  # fallback to pretrained
print("Loading model:", model_path)
model = YOLO(model_path)

app = FastAPI()

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    results = model(img)  # run inference
    boxes = results[0].boxes.xyxy.tolist() if results[0].boxes is not None else []
    classes = results[0].boxes.cls.tolist() if results[0].boxes is not None else []
    conf = results[0].boxes.conf.tolist() if results[0].boxes is not None else []
    return JSONResponse({"model": model_path, "boxes": boxes, "classes": classes, "conf": conf})
