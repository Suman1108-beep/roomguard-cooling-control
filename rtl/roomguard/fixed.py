"""Conservative command selection and signed, saturating fixed-point arithmetic."""
from dataclasses import dataclass
import math

FRAC = 12
SCALE = 1 << FRAC


def q16(value):
    if not math.isfinite(value):
        raise ValueError("Non-finite fixed-point input")
    return min(32767, max(-32768, round(value * SCALE)))


def dot_q12(x, w):
    if len(x) != len(w):
        raise ValueError("Vector lengths differ")
    acc = sum(int(a) * int(b) for a, b in zip(x, w))
    return min(32767, max(-32768, acc >> FRAC))


@dataclass(frozen=True)
class Candidate:
    gain_wh: float
    exposure_upper_kh: float
    temperature_margin_k: float
    action: int


def pack_candidate(c):
    """Round benefits down and constraint costs up; reject unrepresentable input.

    A negative temperature margin means the conservative occupied prediction
    remains below its specified upper bound. Packing never makes a candidate
    easier to admit than its supplied floating-point bounds.
    """
    if not all(math.isfinite(v) for v in
               (c.gain_wh, c.exposure_upper_kh, c.temperature_margin_k)):
        return (0, 65535, 32767, 0)
    gain = math.floor(c.gain_wh)
    risk = math.ceil(max(0, c.exposure_upper_kh) * 1000)
    margin = math.ceil(c.temperature_margin_k * 100)
    if not (-32768 <= gain <= 32767 and 0 <= risk <= 65535
            and -32768 <= margin <= 32767 and 0 < c.action <= 255):
        return (0, 65535, 32767, 0)
    return gain, risk, margin, c.action


def select_fixed(packed, budget_mkh=200, minimum_wh=1, healthy=True):
    """First candidate wins ties. Action zero denotes release to native control."""
    best_gain, action, index = minimum_wh - 1, 0, 255
    if healthy and minimum_wh > 0:
        for i, (gain, risk, margin, code) in enumerate(packed):
            if (code and gain >= minimum_wh and gain > best_gain
                    and risk <= budget_mkh and margin <= 0):
                best_gain, action, index = gain, code, i
    return action, index


def select_float(candidates, budget_kh=.2, minimum_wh=1, healthy=True):
    best, action, index = -math.inf, 0, 255
    if healthy and minimum_wh > 0:
        for i, c in enumerate(candidates):
            if (all(math.isfinite(v) for v in
                    (c.gain_wh, c.exposure_upper_kh, c.temperature_margin_k))
                    and c.action > 0 and c.gain_wh >= minimum_wh
                    and c.gain_wh > best and c.exposure_upper_kh <= budget_kh
                    and c.temperature_margin_k <= 0):
                best, action, index = c.gain_wh, c.action, i
    return action, index


class Watchdog:
    """One tick represents one caller-specified communication interval."""
    def __init__(self, limit=3):
        if limit < 1:
            raise ValueError("Watchdog limit must be positive")
        self.limit, self.age, self.action = limit, limit, 0

    def step(self, fresh, proposed, healthy):
        if not healthy:
            self.age, self.action = self.limit, 0
        elif fresh:
            self.age, self.action = 0, int(proposed)
        elif self.age < self.limit:
            self.age += 1
            if self.age >= self.limit:
                self.action = 0
        else:
            self.action = 0
        return self.action
