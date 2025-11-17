from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")  

    model.train(
        data="dog_cat.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        project="runs_dogcat",
        name="yolov8n_dogcat"
    )
    print("Huấn luyện YOLO hoàn tất.")