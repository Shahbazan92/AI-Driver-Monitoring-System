"""Turns face measurements into a driver state. Pure Python, so it is easy to test."""
from collections import deque

SAFE, WARNING, DANGER = "SAFE", "WARNING", "DANGER"


def expressions(b):
    """Estimate expression strength (0-1) from MediaPipe face blendshapes."""
    both = lambda n: (b.get(n + "Left", 0) + b.get(n + "Right", 0)) / 2
    return {
        "happy": both("mouthSmile"),
        "angry": 0.5 * both("browDown") + 0.25 * both("noseSneer") + 0.25 * both("mouthPress"),
        "upset": 0.5 * both("mouthFrown") + 0.5 * b.get("browInnerUp", 0),
        "surprised": 0.5 * both("eyeWide") + 0.5 * both("browOuterUp"),
    }


class DriverMonitor:
    def __init__(self, sensitivity=1.0, calibrate_s=5.0):
        self.sens, self.calibrate_s = sensitivity, calibrate_s
        self.start = None
        self.samples, self.base = [], None
        self.since = {}
        self.eyes = deque()   # (time, closed)
        self.yawns = deque()
        self.yawning = False

    def _held(self, key, active, t):
        """Seconds the condition has been continuously true."""
        if not active:
            self.since.pop(key, None)
            return 0.0
        return t - self.since.setdefault(key, t)

    def update(self, t, blend, pitch=0.0, yaw=0.0, emotions=None):
        """blend is None when no face is visible. Returns (level, expression, reasons)."""
        if self.start is None:
            self.start = t
        if blend is None:
            self.eyes.clear()
            for k in list(self.since):
                if k != "noface":
                    del self.since[k]
            if self._held("noface", True, t) >= 3:
                return WARNING, "unknown", ["Driver's face is not visible"]
            return SAFE, "unknown", []
        self.since.pop("noface", None)

        expr = expressions(blend)
        if self.base is None:
            self.samples.append((expr, pitch, yaw))
        if self.base is None and t - self.start >= self.calibrate_s:
            n = len(self.samples)
            self.base = {k: sum(s[0][k] for s in self.samples) / n for k in expr}
            self.base["pitch"] = sum(s[1] for s in self.samples) / n
            self.base["yaw"] = sum(s[2] for s in self.samples) / n

        closed = (blend.get("eyeBlinkLeft", 0) + blend.get("eyeBlinkRight", 0)) / 2 > 0.5
        self.eyes.append((t, closed))
        while t - self.eyes[0][0] > 30:
            self.eyes.popleft()
        perclos = sum(c for _, c in self.eyes) / len(self.eyes)

        yawn = self._held("yawn", blend.get("jawOpen", 0) > 0.55, t) >= 1.5
        if yawn and not self.yawning:
            self.yawns.append(t)
        self.yawning = yawn
        while self.yawns and t - self.yawns[0] > 60:
            self.yawns.popleft()

        danger, warn = [], []
        if self._held("closed", closed, t) >= 1.5:
            danger.append("Eyes closed: possible sleep")
        if t - self.eyes[0][0] >= 15 and perclos > 0.25:
            danger.append("Very drowsy: eyes closed too often")
        if len(self.yawns) >= 3:
            warn.append("Frequent yawning: take a break")

        label = "calibrating"
        if self.base:
            away = abs(yaw - self.base["yaw"]) > 30 or abs(pitch - self.base["pitch"]) > 20
            if self._held("away", away, t) >= 3:
                danger.append("Head turned away from the road")
            rise = {k: (v - self.base[k]) * self.sens for k, v in expr.items()}
            top = max(rise, key=rise.get)
            label = top if rise[top] > 0.2 else "neutral"
            if emotions:  # the Hugging Face model's answer replaces the simple rules
                best = max(emotions, key=emotions.get)
                names = {"angry": "angry", "disgust": "angry", "sad": "upset", "fear": "upset",
                         "happy": "happy", "surprise": "surprised", "neutral": "neutral"}
                label = names[best] if emotions[best] * self.sens >= 0.5 else "neutral"
            angry = self._held("angry", label == "angry", t)
            if angry >= 6:
                danger.append("Aggressive expression for several seconds")
            elif angry >= 2:
                warn.append("Driver looks angry: calm down")
            if self._held("upset", label == "upset", t) >= 5:
                warn.append("Driver looks upset: consider stopping")

        if danger:
            return DANGER, label, danger + warn
        return (WARNING if warn else SAFE), label, warn
