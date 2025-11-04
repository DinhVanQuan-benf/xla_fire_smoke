from ultralytics import YOLO


def train_model():
    model = YOLO("../runs/detect/fire_smoke_yolov11_v2/weights/last.pt")
    model.train(
        data="dataset/data.yaml",  # đường dẫn tới dataset của bạn
        epochs=120,
        imgsz=416,
        batch=16,
        device=0,
        resume=True,
        name="fire_smoke_yolov11_v3",
    )


if __name__ == "__main__":
    train_model()
