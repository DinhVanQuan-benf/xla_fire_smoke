from ultralytics import YOLO


def train_model():
    model = YOLO("../runs/detect/fire_smoke_yolov11_v2/weights/last.pt")
    model.train(
        data="dataset/data.yaml",  # đường dẫn tới dataset của bạn
        epochs=120,
        imgsz=640,
        batch=12,
        device=0,
        resume=True,
        lr0=0.002,
        name="fire_smoke_yolov11_v2",
        mosaic=0.3,
        hsv_v=0.3,
        fliplr=0.5,
        patience=15,
    )


if __name__ == "__main__":
    train_model()
