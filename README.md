# Logistics YOLO26s

물류·안전·교통 도메인 20개 클래스를 탐지하는 YOLO26s fine-tune 프로젝트.

## 데이터셋
- [Roboflow — large-benchmark-datasets/logistics-sz9jr (v2)](https://universe.roboflow.com/large-benchmark-datasets/logistics-sz9jr/dataset/2) (CC BY 4.0)
- train 66,211장 / valid 18,988장 / test 9,525장
- 20 classes: `barcode, car, cardboard box, fire, forklift, freight container, gloves, helmet, ladder, license plate, person, qr code, road sign, safety vest, smoke, traffic cone, traffic light, truck, van, wood pallet`

데이터셋은 용량(~5GB)·라이선스 때문에 저장소에 포함하지 않음. 위 링크에서 받아 `data.yaml` 경로에 맞게 배치.

## 학습
- 베이스: `yolo26s.pt` (pretrained)
- 100 epochs, imgsz 640, batch 16, AMP, RTX 4060 8GB
- 환경: WSL2. 장시간 학습 시 RAM 고갈 및 `cudaErrorUnknown` 이슈가 있어 자동 재개 스크립트 사용.

```bash
python train.py          # 처음부터 학습
python resume.py         # last.pt에서 이어서 학습
./auto_resume.sh         # 크래시 시 자동 재개 루프
python predict_demo.py   # test 이미지 샘플 추론(박스 시각화)
```

## 결과 (valid, epoch 100)

| 지표 | 값 |
|---|---|
| Precision | 0.798 |
| Recall | 0.738 |
| mAP@50 | 0.794 |
| mAP@50-95 | 0.605 |

추론 속도: ~6ms/image (RTX 4060).

**클래스별 강약**
- 강함 (mAP50 0.9+): truck, forklift, traffic light, van, safety vest, qr code, traffic cone, cardboard box
- 약함 (놓침 많음): fire (0.52), road sign (0.47), freight container (0.59) — 형태가 모호하거나 데이터가 적은 클래스

### 학습 곡선
![training curves](runs/detect/runs/logistics_yolo26s/results.png)

### 혼동 행렬 (normalized)
![confusion matrix](runs/detect/runs/logistics_yolo26s/confusion_matrix_normalized.png)

### Precision-Recall 곡선
![PR curve](runs/detect/runs/logistics_yolo26s/BoxPR_curve.png)

### Validation 예측 예시
![validation predictions](runs/detect/runs/logistics_yolo26s/val_batch0_pred.jpg)

## 추론 결과 예시 (test 셋, best.pt)

| 트럭 (truck 0.96) | 안전모·작업자 다중 탐지 |
|---|---|
| ![truck](runs/detect/runs/detect/predict_demo/image10.jpg) | ![helmets](runs/detect/runs/detect/predict_demo/image19.jpg) |

| 화재·연기 (어려운 클래스) | 지게차 작업장 |
|---|---|
| ![fire smoke](runs/detect/runs/detect/predict_demo/image8.jpg) | ![forklift](runs/detect/runs/detect/predict_demo/image16.jpg) |

가중치는 `runs/detect/runs/logistics_yolo26s/weights/best.pt`.
