"""YOLO26s training on the logistics dataset (20 classes).

RTX 4060 (8GB) tuned settings. Edit and re-run to resume or change params.
"""
from ultralytics import YOLO

def main():
    # Pretrained YOLO26s checkpoint -> fine-tune on logistics data
    model = YOLO("yolo26s.pt")

    model.train(
        data="data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,          # ~fits 8GB w/ AMP; lower to 12/8 if OOM
        device=0,
        workers=4,         # was 8; lowered to curb host-RAM spikes that froze WSL mid-epoch
        patience=30,       # early stop if no val improvement for 30 epochs
        cache=False,       # 94k imgs too large to cache
        amp=True,          # mixed precision -> less VRAM
        project="runs",
        name="logistics_yolo26s",
        exist_ok=True,
        plots=True,
    )

if __name__ == "__main__":
    main()
