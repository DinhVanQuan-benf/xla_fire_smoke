import cv2
import time
import numpy as np
from ultralytics import YOLO

from fire_utils import FireSmokeAnalyzer
from draw_utils import draw_box, overlay_info
from filter_utils import TemporalFilterIoU
import config


CLASS_NAMES = ["fire", "smoke"]  # Phải đúng thứ tự trong data.yaml


def main(source=0, save_output=False, show=True, device=0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ Không thể mở nguồn video: {source}")
        return

    # --- Model YOLO ---
    model = YOLO("runs/detect/fire_smoke_yolov11_v2/weights/best.pt")

    fps_val = int(cap.get(cv2.CAP_PROP_FPS)) or 10
    w, h = int(cap.get(3)), int(cap.get(4))
    analyzer = FireSmokeAnalyzer(fps=fps_val)

    filter_stable = TemporalFilterIoU(
        persistence=config.MIN_PERSISTENCE,
        iou_thresh=config.IoU_THRESHOLD,
        max_miss=config.MAX_MISS,
    )

    out = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter("./data_test/output3.mp4", fourcc, fps_val, (w, h))
        show = False  # ⚡ Không hiển thị khi đang ghi để tăng tốc

    fps_time = time.time()
    prev_gray = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # --- YOLO inference (nên resize nhẹ nếu cần tốc độ) ---
        results = model.predict(frame, verbose=False, imgsz=640)

        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy().astype(int)

        # --- Lọc các box hợp lệ ---
        valid_detections = [
            (boxes[i], confs[i], classes[i])
            for i in range(len(boxes))
            if confs[i] >= config.CONF_THRESHOLD
        ]
        valid_boxes = [d[0] for d in valid_detections]

        # --- Lọc ổn định IoU ---
        stable_coords = filter_stable.update(valid_boxes)
        stable_boxes, stable_confs, stable_classes = [], [], []

        for sbox in stable_coords:
            best_iou, best_conf, best_cls = 0, None, None
            for box, conf, cls in valid_detections:
                iou = filter_stable.compute_iou(sbox, box)
                if iou > best_iou:
                    best_iou, best_conf, best_cls = iou, conf, cls
            if best_conf is not None and best_iou > 0:
                stable_boxes.append(sbox)
                stable_confs.append(best_conf)
                stable_classes.append(best_cls)

        # --- Xử lý và vẽ box ---
        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion_mask, mag = (None, 0)
        if prev_gray is not None:
            motion_mask, mag = analyzer.motion_mask(prev_gray, cur_gray)
        prev_gray = cur_gray  # ⚡ lưu grayscale thay vì full frame

        for i, box in enumerate(stable_boxes):
            x1, y1, x2, y2 = map(int, box)
            if x2 <= x1 or y2 <= y1:
                continue

            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            conf = stable_confs[i]
            cls_idx = stable_classes[i]
            cls_name = CLASS_NAMES[cls_idx]

            flick, freq = analyzer.flicker_detect(
                roi, [x1, y1, x2, y2], config.FLICKER_STD_THRESHOLD
            )
            color_ok, color_ratio = analyzer.fire_color_hsv(roi)

            moving = False
            if motion_mask is not None:
                region = motion_mask[y1:y2, x1:x2]
                moving = (
                    np.sum(region > 0) / region.size > config.MOTION_RATIO_THRESHOLD
                )

            text = f"{cls_name} {conf:.2f}"
            if flick:
                text += f" Flicker({freq:.1f}Hz)"
            if color_ok:
                text += f" R{color_ratio:.2f}"
            if moving:
                text += f" Flow:{mag:.2f}"

            check_smoke = cls_name == "smoke" and mag < 0.9
            if cls_name == "smoke":
                color = (255, 0, 180)
            else:
                # fire
                if flick and color_ok:
                    color = (0, 0, 255)  # đỏ: lửa thật (đáp ứng cả 3)
                else:
                    color = (0, 255, 255)

            # --- Vẽ box ---
            if not check_smoke:
                draw_box(frame, (x1, y1, x2, y2), text, color)

        # --- Overlay FPS ---
        fps = 1.0 / (time.time() - fps_time)
        fps_time = time.time()
        overlay_info(frame, fps)

        # --- Lưu output ---
        if save_output and out:
            out.write(frame)

        # --- Hiển thị (tùy chọn) ---
        if show:
            cv2.imshow("🔥 Fire & Smoke Detection", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC để thoát
                break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="Đường dẫn video hoặc webcam index")
    p.add_argument("--save_output", action="store_true", help="Lưu video đầu ra")
    args = p.parse_args()

    src = 0 if args.source == "0" else args.source
    main(src, save_output=args.save_output)
