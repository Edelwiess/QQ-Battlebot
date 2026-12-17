"""Per-process estimate from successful chart deliveries; no chat data retained."""
from collections import deque
from statistics import median
from threading import Lock

DEFAULT_SECONDS = 60

class Estimate:
    def __init__(self):
        self.samples = deque(maxlen=8)
        self.lock = Lock()

    def observe(self, seconds):
        if 2 <= seconds <= 300:
            with self.lock:
                self.samples.append(seconds)

    def typical(self):
        with self.lock:
            return median(self.samples) if len(self.samples)>=3 else DEFAULT_SECONDS

    def message(self, ahead=0):
        # Count the first job at full length: we do not know its remaining time.
        estimate = (ahead+1)*self.typical()
        if estimate < 55:
            label = f"{max(10,round(estimate/10)*10)} 秒"
        elif estimate < 65:
            label = "1 分钟"
        else:
            half = max(2,round(estimate/30))
            label = f"{half//2}{'.5' if half%2 else ''} 分钟"
        if ahead:
            end="，可能超过 QQ 回复时限。" if estimate>=270 else "。"
            return f"已排队，前面还有 {ahead} 单（含正在处理），预计约 {label}出结果"+end
        return f"正在分析，预计约 {label}出结果。"
