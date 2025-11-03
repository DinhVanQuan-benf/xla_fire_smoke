import cv2, numpy as np
from collections import deque


class FireSmokeAnalyzer:
    def __init__(self, fps=20):
        self.fps = fps
        self.hist = {}
        self.temp_filter = {}

    def brightness(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))

    def key_from_box(self, x1, y1, x2, y2):
        """Sinh khóa ổn định từ tọa độ box (làm tròn để gom theo lưới ~20px)"""
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        return (round(cx / 20), round(cy / 20))

    def temporal_smooth(self, key, val, alpha=0.6):
        """Làm mượt độ sáng theo thời gian"""
        prev = self.temp_filter.get(key, val)
        smooth = alpha * prev + (1 - alpha) * val
        self.temp_filter[key] = smooth
        return smooth

    # ⚡️ FLICKER DETECT (đã cải tiến)
    def flicker_detect(self, region, box, threshold=10):
        """
        region: vùng ảnh (ROI)
        box: [x1, y1, x2, y2] để tạo key ổn định theo vị trí
        """
        if isinstance(box, (list, tuple)) and len(box) == 4:
            key = self.key_from_box(*box)
        else:
            key = box  # fallback nếu truyền sẵn key

        b = self.brightness(region)
        b = self.temporal_smooth(key, b)
        self.hist.setdefault(key, deque(maxlen=40)).append(b)
        values = self.hist[key]

        if len(values) < 10:
            return False, 0.0

        std = np.std(values)
        if std < threshold:
            return False, 0.0

        f = np.fft.rfft(values - np.mean(values))
        freq = np.fft.rfftfreq(len(values), d=1 / self.fps)
        dominant = freq[np.argmax(np.abs(f))]
        flicker_like = 1 <= dominant <= 15  # 4–15 Hz là dải nhấp nháy của lửa

        return (flicker_like and std > threshold), dominant

    # ---- Phân tích màu HSV ----
    def fire_color_hsv(self, region):
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

        # --- 1️⃣ Vùng màu đỏ-vàng (màu lửa thật) ---
        lower_fire1 = np.array([0, 100, 100])
        upper_fire1 = np.array([25, 255, 255])  # đỏ đến cam

        lower_fire2 = np.array([25, 80, 80])
        upper_fire2 = np.array([50, 255, 255])  # cam đến vàng

        mask1 = cv2.inRange(hsv, lower_fire1, upper_fire1)
        mask2 = cv2.inRange(hsv, lower_fire2, upper_fire2)
        fire_mask = cv2.bitwise_or(mask1, mask2)

        # --- 2️⃣ Vùng trắng chói (ánh sáng mạnh, không phải lửa) ---
        lower_white = np.array([0, 0, 200])  # S thấp, V cao → sáng trắng
        upper_white = np.array([180, 50, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)

        # --- 3️⃣ Lấy vùng lửa TRỪ vùng trắng chói ---
        mask = cv2.bitwise_and(fire_mask, cv2.bitwise_not(white_mask))

        # --- 4️⃣ Làm mịn mặt nạ để giảm nhiễu ---
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

        # --- 5️⃣ Tính tỷ lệ pixel màu lửa ---
        ratio = np.sum(mask > 0) / mask.size
        return ratio > 0.25, ratio  # True nếu >= 25% vùng có màu lửa

    # ---- Phát hiện chuyển động bằng Optical Flow ----
    def motion_mask(self, prev_gray, cur_gray):
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, cur_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mask = (mag > 1.5).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return mask, np.mean(mag)
