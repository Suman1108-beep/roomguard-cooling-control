"""Candidate-generating MPC plus a hardware-compatible command selector.

Additional exposure is estimated against a learned native shadow trajectory.
Absolute predicted temperature protection is separate. Neither is a physical
safety guarantee. True native counterfactuals are visible only to evaluation.
"""
import numpy as np
from .fixed import Candidate, pack_candidate, select_fixed, select_float
from .plant import DT, LOWER, UPPER, nominal_setpoint

ACTION_TABLE = np.array([[0., 0.], [.5, .5], [1., 1.], [2., 2.],
                         [1., 0.], [0., 1.], [2., 0.], [0., 2.]])
CONTROL_START, CONTROL_END = 14., 18.


def valid_observation(o):
    if o is None or o['age'] > 0:
        return False
    return (np.isfinite(o['temperature']).all() and np.isfinite(o['power']).all()
            and np.isfinite(o['occupancy']).all() and np.isfinite(o['outdoor'])
            and np.isfinite(o['solar']) and np.isfinite(o['hour'])
            and np.isfinite(o['setpoint'])
            and np.all((o['temperature'] >= 0) & (o['temperature'] <= 50)))


class PredictiveController:
    def __init__(self, model, robust=True, fixed=True):
        self.model, self.robust, self.fixed = model, robust, fixed
        self.spent = np.zeros(2)
        self.frames = []
        self.last_sample = -1
        self.previous = None
        self.shadow_t = None
        self.shadow_power = None

    def update_exposure(self, o):
        if self.previous is None:
            self.shadow_t = o['temperature'].copy()
            self.shadow_power = o['power'].copy()
        else:
            last = self.previous
            elapsed = o['sample_time'] - last['sample_time']
            protect = ((last['occupancy'] > 0)
                       | (8 <= last['hour'] % 24 < 18)).astype(float)
            old_shadow = self.shadow_t.copy()
            for k in range(elapsed):
                self.shadow_t, self.shadow_power = self.model.step(
                    self.shadow_t, last['outdoor'], last['solar'], last['occupancy'],
                    nominal_setpoint(last['hour'] + k * DT), self.shadow_power)
            measured = (last['temperature'] + o['temperature']) / 2
            baseline = (old_shadow + self.shadow_t) / 2
            actual_excursion = np.maximum(measured - UPPER, 0) + np.maximum(LOWER - measured, 0)
            native_excursion = np.maximum(baseline - UPPER, 0) + np.maximum(LOWER - baseline, 0)
            self.spent += elapsed * DT * protect * (actual_excursion - native_excursion)
        self.previous = dict(o)
        self.last_sample = o['sample_time']

    def choose(self, o):
        if not valid_observation(o):
            return np.zeros(2)
        t = o['temperature']
        if not np.all(np.isfinite(t)) or np.any((t < 0) | (t > 50)):
            return np.zeros(2)
        if o['sample_time'] != self.last_sample:
            self.update_exposure(o)
        if not CONTROL_START <= o['hour'] < CONTROL_END:
            return np.zeros(2)
        horizon = 12
        forecast = self.model.occupancy_forecast(o['hour'], o['occupancy'], horizon)
        # A missed presence must not remove the temperature bound: scheduled
        # occupied time or non-negligible forecast protects the zone.
        protect = np.maximum(forecast > .1,
            np.array([8 <= (o['hour'] + k * DT) % 24 < 18 for k in range(horizon)])[:, None])
        scores = []
        members = range(len(self.model.w)) if self.robust else [None]
        for member in members:
            temps = np.vstack([np.broadcast_to(t, (len(ACTION_TABLE), 2)), self.shadow_t])
            powers = np.vstack([np.broadcast_to(o['power'], (len(ACTION_TABLE), 2)), self.shadow_power])
            energy = np.zeros(len(temps)); exposure = np.zeros_like(temps)
            native_lower_exposure = np.zeros(2)
            max_margin = np.full(len(temps), -100.)
            for k in range(horizon):
                # Every candidate is a 15-minute pulse followed by recovery.
                hour = o['hour'] + k * DT
                offsets = (np.vstack([ACTION_TABLE, np.zeros(2)])
                           if k < 3 and CONTROL_START <= hour < CONTROL_END else np.zeros_like(temps))
                next_t, powers = self.model.step(temps, o['outdoor'], o['solar'],
                    forecast[k], nominal_setpoint(hour) + offsets, powers, member)
                margin = self.model.data['horizon_error_margin_k'] if self.robust else 0.
                upper_t = np.maximum(temps, next_t) + margin
                lower_t = np.minimum(temps, next_t) - margin
                exposure += DT * protect[k] * (np.maximum(upper_t - UPPER, 0)
                                               + np.maximum(LOWER - lower_t, 0))
                # Lower bound on native exposure under the same error margin;
                # subtracting it does not credit uncertain baseline discomfort.
                native_lower_exposure += DT * protect[k] * (
                    np.maximum(lower_t[-1] - UPPER, 0)
                    + np.maximum(LOWER - upper_t[-1], 0))
                absolute_margin = np.maximum(upper_t - (UPPER + .1), (LOWER - .1) - lower_t)
                candidate_margin = np.where(protect[k], absolute_margin, -100.).max(1)
                max_margin = np.maximum(max_margin, candidate_margin)
                energy += powers.sum(1) * DT
                temps = next_t
            # Penalize final heat debt relative to native forecast. The coefficient
            # is an explicit fixture assumption, not a calibrated building COP.
            energy += .2 * np.maximum(temps - temps[0], 0).sum(1)
            scores.append((1000 * (energy[0] - energy[:-1]),
                           (exposure[:-1] - native_lower_exposure + self.spent).max(1), max_margin[:-1]))
        gain = np.min([v[0] for v in scores], axis=0)
        risk = np.max([v[1] for v in scores], axis=0)
        margin = np.max([v[2] for v in scores], axis=0)
        candidates = [Candidate(float(gain[i]), float(risk[i]), float(margin[i]), i)
                      for i in range(1, len(ACTION_TABLE))]
        packed = [pack_candidate(c) for c in candidates]
        action, _ = select_fixed(packed) if self.fixed else select_float(candidates)
        self.frames.append(packed)
        return ACTION_TABLE[action].copy()


class RuleController:
    def __init__(self, kind):
        self.kind = kind
        self.latched = np.zeros(2, dtype=bool)
        self.load = np.zeros(2)

    def choose(self, o):
        if not valid_observation(o) or self.kind == 'native':
            return np.zeros(2)
        h = o['hour']
        if not CONTROL_START <= h < CONTROL_END:
            return np.zeros(2)
        if self.kind == 'five_minute':
            return np.full(2, 2. if h < CONTROL_START + DT - 1e-8 else 0.)
        if self.kind == 'fixed':
            return np.full(2, 2.)
        if self.kind != 'feedback':
            raise ValueError('Unknown rule')
        occ = o['occupancy'] > 0
        excess = o['temperature'] - o['setpoint']
        self.latched |= occ & ((excess >= .1) | (self.load >= .075))
        self.load += DT * occ * np.maximum(excess, 0)
        return 2. * (~self.latched)
