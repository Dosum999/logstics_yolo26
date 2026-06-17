"""Resume YOLO26s training from the last checkpoint.

Used after a crash (e.g. the epoch-81 cudaErrorUnknown on 2026-06-16).
resume=True reads epochs/batch/workers etc. from last.pt — do NOT re-pass them.
"""
from ultralytics import YOLO

def main():
    model = YOLO("runs/detect/runs/logistics_yolo26s/weights/last.pt")
    model.train(resume=True)

if __name__ == "__main__":
    main()
