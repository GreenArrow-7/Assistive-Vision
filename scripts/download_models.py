"""Pre-download models so the first /analyze call is fast."""
from ultralytics import YOLO
import easyocr

print("Downloading YOLOv8n (COCO)…")
YOLO("yolov8n.pt")
print("Downloading EasyOCR English models…")
easyocr.Reader(["en"], gpu=False, verbose=True)
print("Downloading the sentence-embedding model for meaning-based search (about 90 MB)…")
from pathlib import Path
from urllib.request import urlretrieve
target = Path(__file__).resolve().parent.parent / "models" / "semantic"
target.mkdir(parents=True, exist_ok=True)
for name, remote in (("model.onnx", "onnx/model.onnx"), ("tokenizer.json", "tokenizer.json")):
    if not (target / name).exists():
        urlretrieve("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/" + remote, target / name)
print("Done. Start the server: uvicorn server.main:app --host 0.0.0.0 --port 8000")
