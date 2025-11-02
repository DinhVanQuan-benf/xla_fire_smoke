from ultralytics import YOLO


def train_model():
    model = YOLO("yolo11s.pt")
    model.train(
        data="datasets/fire-smoke/data.yaml",  # đường dẫn tới dataset của bạn
        epochs=100,
        imgsz=512,
        batch=16,
        device=0,
        name="fire_smoke_yolov11",
    )


if __name__ == "__main__":
    train_model()
