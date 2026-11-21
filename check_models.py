from ultralytics import YOLO

for filename in ["best.pt", "best_2.pt"]:
    model = YOLO(filename)

    print("=" * 50)
    print("파일:", filename)
    print("Task:", model.task)
    print("Classes:", model.names)