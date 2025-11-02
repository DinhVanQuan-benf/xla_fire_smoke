import cv2, time, numpy as np
from ultralytics import YOLO

from fire_utils import FireSmokeAnalyzer
from draw_utils import draw_box, overlay_info
from filter_utils import TemporalFilter  # Đảm bảo import TemporalFilter
import config

# Định nghĩa tên lớp (Phải khớp với data.yaml: 0=fire, 1=smoke)
CLASS_NAMES = ["smoke", "fire"]
# Nếu bạn vẫn chưa sửa config.py, hãy giảm ngưỡng CONF_THRESHOLD tạm thời ở đây:
# config.CONF_THRESHOLD = 0.2


def main(source=0, save_output=False):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ Không thể mở nguồn video: {source}")
        return

    # Thay đổi tên model nếu cần (để khớp với tên thư mục đã train)
    model = YOLO("runs/detect/fire_smoke_yolov11/weights/best.pt")

    # Lấy FPS của camera để dùng trong Analyzer
    fps_val = cap.get(cv2.CAP_PROP_FPS) or 20
    analyzer = FireSmokeAnalyzer(fps=fps_val)

    # KHỞI TẠO BỘ LỌC ỔN ĐỊNH
    filter_stable = TemporalFilter(persistence=config.MIN_PERSISTENCE)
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

        # --- Dự đoán YOLO ---
        results = model(frame, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy().astype(int)

        # --- LỌC CONFIDENCE (Bước 1) ---
        valid_detections = []
        valid_boxes = []
        valid_map = {}  # Map tọa độ (đã làm tròn) đến (conf, cls)

        for i in range(len(boxes)):
            if confs[i] >= config.CONF_THRESHOLD:
                box = boxes[i]
                conf = confs[i]
                cls = classes[i]
                valid_detections.append((box, conf, cls))
                valid_boxes.append(box)

                # Tạo key: Tọa độ đã làm tròn (giống TemporalFilter)
                key = tuple(np.round(box, 1))
                valid_map[key] = (conf, cls)

        # --- LỌC ỔN ĐỊNH THEO THỜI GIAN (Bước 2) ---
        # stable_coords chỉ chứa danh sách tọa độ [x1, y1, x2, y2]
        stable_coords = filter_stable.update(valid_boxes)

        stable_boxes = []
        stable_confs = []
        stable_classes = []

        # --- ÁNH XẠ NGƯỢC (Mapping) (Bước 3) ---
        # Lấy lại confidence và class từ map
        for box in stable_coords:
            key = tuple(np.round(box, 1))
            # Tra cứu thông tin đã lưu trữ (phải luôn có)
            conf, cls = valid_map.get(key, (None, None))

            if conf is not None:
                stable_boxes.append(box)
                stable_confs.append(conf)
                stable_classes.append(cls)

        # --- Duyệt qua từng box ĐÃ ỔN ĐỊNH ---
        for i, box in enumerate(stable_boxes):
            x1, y1, x2, y2 = map(int, box)
            conf = stable_confs[i]
            cls_idx = stable_classes[i]
            cls_name = CLASS_NAMES[cls_idx]

            roi = frame[int(y1) : int(y2), int(x1) : int(x2)]
            if roi.size == 0:
                continue

            # -- Flicker detection (nâng cao bằng FFT)
            flick, freq = analyzer.flicker_detect(roi, i, config.FLICKER_STD_THRESHOLD)

            # -- Fire color check (HSV)
            color_ok, color_ratio = analyzer.fire_color_hsv(roi)

            # -- Motion detection (Optical flow)
            moving, mag = False, 0
            if prev_frame is not None:
                prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                motion_mask, mag = analyzer.motion_mask(prev_gray, cur_gray)
                region = motion_mask[int(y1) : int(y2), int(x1) : int(x2)]
                moving = (
                    np.sum(region > 0) / region.size > config.MOTION_RATIO_THRESHOLD
                )

            # 🧾 Tổng hợp thông tin hiển thị (Nhãn lớp + Confidence + Phân tích)
            text = f"{cls_name} {conf:.2f}"
            if flick:
                text += f" 🔥Flicker({freq:.1f}Hz)"
            if color_ok:
                text += f" R{color_ratio:.2f}"
            if moving:
                text += f" 💨Flow:{mag:.2f}"

            # --- Màu khung: đỏ = cháy xác nhận, vàng = nghi ngờ ---
            # Box chỉ chuyển sang đỏ khi là 'fire' và thỏa mãn cả 3 điều kiện bổ sung
            is_confirmed_fire = cls_name == "fire" and flick and color_ok and moving
            color = (0, 0, 255) if is_confirmed_fire else (0, 255, 255)  # Đỏ hoặc Vàng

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
