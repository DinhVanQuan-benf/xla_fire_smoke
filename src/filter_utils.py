from collections import defaultdict, deque
import numpy as np


class TemporalFilter:
    def __init__(self, persistence=3):
        self.history = defaultdict(lambda: deque(maxlen=persistence))

    def update(self, boxes):
        # boxes: danh sách [x1, y1, x2, y2]
        confirmed = []
        for i, b in enumerate(boxes):
            key = tuple(np.round(b, 1))
            self.history[key].append(True)
            if len(self.history[key]) >= self.history[key].maxlen:
                confirmed.append(b)
        # dọn dẹp các box cũ
        to_del = [k for k, v in self.history.items() if len(v) == 0]
        for k in to_del:
            del self.history[k]
        return confirmed
