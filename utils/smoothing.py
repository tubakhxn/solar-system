import numpy as np

class EMA:
    def __init__(self, alpha=0.5):
        self.alpha = float(alpha)
        self.value = None

    def update(self, x):
        arr = np.asarray(x, dtype=np.float32)
        if self.value is None:
            self.value = arr.copy()
        else:
            self.value = self.alpha * arr + (1.0 - self.alpha) * self.value
        return self.value
