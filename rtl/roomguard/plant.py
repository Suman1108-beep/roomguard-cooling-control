"""Two-zone, two-state-per-zone engineering fixture; NOT an independent benchmark.

    Temperatures are Celsius, powers kW, time hours. Occupancy changes affect
    both physical heat gains and truth-based scoring. No future signals leave
    the simulator through the observation API.
"""
from dataclasses import dataclass
import numpy as np

DT = 1 / 12
LOWER, UPPER = 22., 25.


def nominal_setpoint(hour):
    return 24. if 8 <= hour % 24 < 18 else 28.


class RoomPlant:
    def __init__(self, seed, variant=0):
        self.rng = np.random.default_rng(seed)
        self.variant, self.step_index = variant, 0
        self.air = np.array([25.3, 25.0])
        self.mass = np.array([25.0, 25.4])
        self.cool = np.zeros(2)
        self.switch = np.zeros(2, dtype=bool)
        self.power = np.zeros(2)
        self.start = self.rng.normal([8.6, 9.1], .45)
        self.end = self.rng.normal([17.2, 16.8], .5)
        self.weather_shift = self.rng.uniform(-1.5, 1.5)

    def signals(self):
        h = self.step_index * DT
        outdoor = 29. + self.weather_shift + 5. * np.sin((h - 9) * np.pi / 12)
        sun = max(0., 700. * np.sin((h - 6) * np.pi / 12))
        occupied = ((h >= self.start) & (h < self.end)
                    & ~((h >= 12.4) & (h < 13.1))).astype(float)
        return h, outdoor, sun, occupied

    def observe(self):
        h, out, sun, occ = self.signals()
        return dict(time=self.step_index, hour=h, temperature=self.air.copy(),
                    outdoor=out, solar=sun, occupancy=occ.copy(),
                    power=self.power.copy(), setpoint=nominal_setpoint(h))

    def step(self, offsets):
        h, out, sun, occ = self.signals()
        sp = nominal_setpoint(h) + np.asarray(offsets)
        self.switch = np.where(self.air > sp + .15, True,
                               np.where(self.air < sp - .15, False, self.switch))
        self.cool += .45 * (self.switch.astype(float) - self.cool)
        capacity = np.array([3.2, 3.0]) * (1 + .08 * self.variant)
        resistance = np.array([3.8, 4.5]) * (1 + .12 * self.variant)
        capacitance = np.array([.55, .7]) * (1 + .1 * self.variant)
        flux = ((out - self.air) / resistance + (self.mass - self.air) / 1.7
                + .07 * (self.air[::-1] - self.air)
                + np.array([.45, .32]) * sun / 1000 + .25 * occ
                - capacity * self.cool)
        previous = self.air.copy()
        self.air += DT * flux / capacitance
        self.mass += DT * (previous - self.mass) / (1.7 * np.array([4., 5.]))
        cop = np.clip(3.4 - .035 * (out - 25), 2.5, 3.8)
        self.power = capacity * self.cool / cop + .045
        energy = self.power.sum() * DT
        mid = (self.air + previous) / 2
        exposure = occ * (np.maximum(mid - UPPER, 0) + np.maximum(LOWER - mid, 0)) * DT
        self.step_index += 1
        return dict(energy_kwh=float(energy), exposure=exposure,
                    true_occupancy=occ, temperature=self.air.copy(),
                    actual_offsets=np.asarray(offsets).copy())


@dataclass
class Faults:
    noise_k: float = 0.
    bias_k: float = 0.
    drop_probability: float = 0.
    false_vacancy_probability: float = 0.
    false_presence_probability: float = 0.
    command_loss_probability: float = 0.
    delay_steps: int = 0


class VirtualDevices:
    """Causal sensor and actuator interface; faults indexed independently of policy."""
    def __init__(self, seed, faults=None):
        self.rng = np.random.default_rng(seed)
        self.f = faults or Faults()
        self.last = None
        self.queue = []
        self.applied = np.zeros(2)
        self.expiry = -1
        self.command_id = 0
        self.applied_id = 0

    def observe(self, truth):
        # Draw all random variables at every step, even on packet loss, to preserve
        # the matched exogenous fault scenario across different policies.
        noise = self.rng.normal(0, self.f.noise_k, 2)
        flip = self.rng.random(2)
        drop = self.rng.random() < self.f.drop_probability
        if not drop:
            o = dict(truth)
            o['temperature'] = truth['temperature'] + noise + self.f.bias_k
            present = truth['occupancy'] > 0
            o['occupancy'] = np.where(present,
                flip >= self.f.false_vacancy_probability,
                flip < self.f.false_presence_probability).astype(float)
            o['sample_time'] = truth['time']
            self.last = o
        if self.last is None:
            return None
        o = dict(self.last)
        o['time'], o['hour'] = truth['time'], truth['hour']
        o['age'] = truth['time'] - o['sample_time']
        o['applied_offsets'], o['applied_id'] = self.applied.copy(), self.applied_id
        return o

    def command(self, time, offsets, expiry_steps=3):
        self.command_id += 1
        if self.rng.random() >= self.f.command_loss_probability:
            self.queue.append((time + self.f.delay_steps, time + expiry_steps,
                               self.command_id, np.round(np.asarray(offsets) * 4) / 4))
        due = [q for q in self.queue if q[0] <= time and q[1] > time]
        self.queue = [q for q in self.queue if q[0] > time and q[1] > time]
        if due:
            _, self.expiry, self.applied_id, self.applied = max(due, key=lambda q: q[2])
        if time >= self.expiry:
            self.applied = np.zeros(2)
        return self.applied.copy()
