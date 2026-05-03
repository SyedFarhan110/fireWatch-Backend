import numpy as np

class TrendAnalyzer:
    def __init__(self, max_history=10):
        self.history = []
        self.max_history = max_history

    def update(self, value):
        self.history.append(value)

        if len(self.history) > self.max_history:
            self.history.pop(0)

    def get_trend(self):
        if len(self.history) < 3:
            return "Not enough data"

        recent_avg = float(np.mean(self.history[-3:]))
        if len(self.history) >= 6:
            prev_avg = float(np.mean(self.history[-6:-3]))
        else:
            prev_avg = float(self.history[0])

        if recent_avg > prev_avg:
            return "Increasing 🔥"
        elif recent_avg < prev_avg:
            return "Decreasing 📉"
        else:
            return "Stable ➖"
