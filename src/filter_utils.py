import numpy as np


class TemporalFilterIoU:
    def __init__(self, persistence=2, iou_thresh=0.5, max_miss=1):
        """
        persistence: số frame tối thiểu để box được xác nhận
        iou_thresh: ngưỡng IoU để xem 2 box là cùng thực thể
        max_miss: số frame tối đa có thể mất trước khi xóa khỏi history
        """
        self.history = []  # list of dicts: {'coords':[], 'count':int, 'miss':int}
        self.persistence = persistence
        self.iou_thresh = iou_thresh
        self.max_miss = max_miss

    @staticmethod
    def compute_iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / (boxAArea + boxBArea - interArea + 1e-6)

    def update(self, boxes):
        """
        boxes: list of [x1,y1,x2,y2] của frame hiện tại
        return: list box đã ổn định (count >= persistence)
        """
        confirmed = []

        # đánh dấu tất cả box trong frame hiện tại
        matched_history = set()
        for b in boxes:
            found = False
            for i, h in enumerate(self.history):
                iou = self.compute_iou(b, h["coords"])
                if iou >= self.iou_thresh:
                    # cộng dồn frame
                    h["coords"] = b  # cập nhật tọa độ mới
                    h["count"] += 1
                    h["miss"] = 0
                    matched_history.add(i)
                    found = True
                    break
            if not found:
                # box mới -> thêm vào history
                self.history.append({"coords": b, "count": 1, "miss": 0})

        # tăng miss cho các box không matched
        for i, h in enumerate(self.history):
            if i not in matched_history:
                h["miss"] += 1

        # loại bỏ box mất quá max_miss frame
        self.history = [h for h in self.history if h["miss"] <= self.max_miss]

        # trả về các box đã đạt persistence
        for h in self.history:
            if h["count"] >= self.persistence:
                confirmed.append(h["coords"])

        return confirmed
