import cv2, time, numpy as np
from ultralytics import YOLO

from fire_utils import FireSmokeAnalyzer
from draw_utils import draw_box, overlay_info
from filter_utils import TemporalFilterIoU  # dùng class IoU mới
import config

CLASS_NAMES = ["fire", "smoke"]  # Phải đúng thứ tự trong data.yaml


def main(source=0, save_output=False):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ Không thể mở nguồn video: {source}")
        return

    model = YOLO("runs/detect/fire_smoke_yolov11_v2/weights/best.pt")
    fps_val = cap.get(cv2.CAP_PROP_FPS) or 20
    analyzer = FireSmokeAnalyzer(fps=fps_val)

    filter_stable = TemporalFilterIoU(
        persistence=config.MIN_PERSISTENCE,
        iou_thresh=config.IoU_THRESHOLD,
        max_miss=config.MAX_MISS,
    )
    prev_frame = None
    out = None

    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(
            "output.mp4", fourcc, 20.0, (int(cap.get(3)), int(cap.get(4)))
        )

    fps_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy().astype(int)

        valid_detections = []
        valid_boxes = []

        for i in range(len(boxes)):
            if confs[i] >= config.CONF_THRESHOLD:
                box = boxes[i]
                conf = confs[i]
                cls = classes[i]
                valid_detections.append((box, conf, cls))
                valid_boxes.append(box)

        # --- Lọc ổn định theo IoU ---
        stable_coords = filter_stable.update(valid_boxes)

        stable_boxes, stable_confs, stable_classes = [], [], []
        for sbox in stable_coords:
            # Mapping stable box về conf/class dựa trên IoU
            best_iou, best_conf, best_cls = 0, None, None
            for det in valid_detections:
                box, conf, cls = det
                iou = filter_stable.compute_iou(sbox, box)
                if iou > best_iou:
                    best_iou, best_conf, best_cls = iou, conf, cls
            if best_conf is not None and best_iou > 0:
                stable_boxes.append(sbox)
                stable_confs.append(best_conf)
                stable_classes.append(best_cls)

        # --- Hiển thị ---
        for i, box in enumerate(stable_boxes):
            x1, y1, x2, y2 = map(int, box)
            conf = stable_confs[i]
            cls_idx = stable_classes[i]
            cls_name = CLASS_NAMES[cls_idx]

            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            flick, freq = analyzer.flicker_detect(
                roi, [x1, y1, x2, y2], config.FLICKER_STD_THRESHOLD
            )
            color_ok, color_ratio = analyzer.fire_color_hsv(roi)

            moving, mag = False, 0
            if prev_frame is not None:
                prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                motion_mask, mag = analyzer.motion_mask(prev_gray, cur_gray)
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

            is_confirmed_fire = cls_name == "fire" and flick and color_ok and moving
            color = (0, 0, 255) if is_confirmed_fire else (0, 255, 255)

            draw_box(frame, (x1, y1, x2, y2), text, color)

        prev_frame = frame.copy()
        fps = 1.0 / (time.time() - fps_time)
        fps_time = time.time()
        overlay_info(frame, fps)

        cv2.imshow("Fire & Smoke Detection", frame)
        if save_output and out:
            out.write(frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="Video path or webcam index")
    p.add_argument("--save_output", action="store_true")
    args = p.parse_args()
    src = 0 if args.source == "0" else args.source
    main(src, args.save_output)
