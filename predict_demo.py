"""Run best.pt on a spread-out sample of test images and save annotated results.

Output: runs/detect/predict_demo/  (annotated .jpg with boxes + labels)
"""
import os, glob
from ultralytics import YOLO

imgs = sorted(glob.glob("test/images/*.jpg"))
N = 24
step = max(1, len(imgs) // N)
sample = imgs[::step][:N]

model = YOLO("runs/detect/runs/logistics_yolo26s/weights/best.pt")
model.predict(
    source=sample,
    conf=0.25,          # 기본 임계값
    save=True,
    project="runs/detect",
    name="predict_demo",
    exist_ok=True,
    line_width=2,
)
print(f"\nDONE: {len(sample)} images -> runs/detect/predict_demo/")
