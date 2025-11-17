from ultralytics import YOLO
#tạo thư mục runs/detect/predict
YOLO("yolov8s.pt").predict("data/test", save=True)

model.predict(
    source="data/test",
    imgsz=640,
    save=True,
    project="runs/detect",
    name="dogcat",      # cố định tên thư mục
    exist_ok=True       # cho phép ghi đè
)


print("Xong, ảnh lưu trong runs/detect/")
