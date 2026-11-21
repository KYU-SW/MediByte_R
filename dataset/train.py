from ultralytics import YOLO

# 1. YOLOv8 가장 가벼운 모델(나노 버전) 불러오기
model = YOLO('yolov8n.pt')

# 2. 방금 설정한 data.yaml을 바탕으로 학습 시작
results = model.train(
    data='data.yaml', 
    epochs=50,        # 전체 데이터 학습 반복 횟수
    imgsz=640,        # 이미지 크기
    batch=16          # 한 번에 처리할 이미지 묶음 수
)