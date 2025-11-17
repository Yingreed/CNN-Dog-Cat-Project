from ultralytics import YOLO

model = YOLO("runs_dogcat/yolov8n_dogcat/weights/best.pt")

results = model.predict(
    source="data/test",
    imgsz=640,
    save=True
)

print("Xong. Ảnh dự đoán lưu trong runs/detect/")
