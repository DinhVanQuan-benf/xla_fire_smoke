import cv2, numpy as np
from collections import deque


class FireSmokeAnalyzer:
    def __init__(self, fps=20):
        self.hist = {}
        self.fps = fps

    # ---- Độ sáng trung bình ----
    def brightness(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return np.mean(gray)

    # ---- Flicker detection nâng cao ----
    def flicker_detect(self, region, idx, threshold=10):
        b = self.brightness(region)
        self.hist.setdefault(idx, deque(maxlen=40)).append(b)
        values = self.hist[idx]
        if len(values) < 15:
            return False, 0
        std = np.std(values)
        # Tính tần số dao động đơn giản (FFT)
        f = np.fft.rfft(values - np.mean(values))
        freq = np.fft.rfftfreq(len(values), d=1 / self.fps)
        dominant = freq[np.argmax(np.abs(f))]
        flicker_like = 4 <= dominant <= 15  # 4–15Hz ~ nhấp nháy lửa
        return (std > threshold and flicker_like), dominant

    # ---- Phân tích màu HSV ----
    def fire_color_hsv(self, region):
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 100, 100])
        upper = np.array([50, 255, 255])  # đỏ đến vàng
        mask = cv2.inRange(hsv, lower, upper)
        ratio = np.sum(mask > 0) / mask.size
        return ratio > 0.25, ratio

    # ---- Phát hiện chuyển động bằng Optical Flow ----
    def motion_mask(self, prev_gray, cur_gray):
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, cur_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mask = (mag > 1.5).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return mask, np.mean(mag)
