"""Development controller: screen interventions together with feedback recovery.

The empirical error envelope and arrival stress case are engineering safeguards,
not a probabilistic comfort guarantee. Original v1 controllers remain unchanged.
"""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from control import ScenarioMPC, DT_H, H, discomfort, native, tariff, thermal_features, weather_path


def candidate_actions():
    """Exactly the v1 action prefixes; no extra search budget for this method."""
    rng = np.random.default_rng(7341)
    offsets = np.array([-.6, 0, .6, 1.2, 2., 5.5])
    vectors = [np.zeros(5)] + [np.full(5, v) for v in [-.6, .6, 1.2, 2., 5.5]]
    vectors.extend(np.eye(5)[j] * v for j in range(5) for v in [.6, 1.2, 2., 5.5])
    vectors.extend(rng.choice(offsets, size=(16, 5)))
    candidates = [(v, d) for v in vectors for d in (3, 6, 12)]
    actions = np.zeros((len(candidates), H, 5))
    for j, (v, d) in enumerate(candidates):
        actions[j, :d] = v
    return actions, np.array([d for _, d in candidates])


def envelope_discomfort(temperature, lower_error, upper_error):
    """Largest band violation at either endpoint of a temperature interval."""
    return np.maximum(discomfort(temperature - lower_error),
                      discomfort(temperature + upper_error))


def recovery_setpoint(clock, temperature, exposure, budget):
    """Feedback backup; heating hours and temperature floor remain respected."""
    if native(clock) > 25:
        return np.full_like(temperature, native(clock))
    need_cooling = (temperature > 24.6) | ((exposure > .8 * budget) & (temperature > 24.0))
    return np.where(need_cooling, 23.3, 23.9)


class RecoveryMPC(ScenarioMPC):
    def __init__(self, *args, calibration_path, **kwargs):
        super().__init__(*args, **kwargs)
        calibration = json.loads(Path(calibration_path).read_text())
        thermal_path = args[0] if args else kwargs['thermal_path']
        if calibration['model_sha256'] != hashlib.sha256(Path(thermal_path).read_bytes()).hexdigest():
            raise ValueError('Calibration belongs to a different thermal model')
        self.lower = np.asarray(calibration['lower_temperature_error_K'])
        self.upper = np.asarray(calibration['upper_temperature_error_K'])
        if self.lower.shape != (H, 5) or self.upper.shape != (H, 5):
            raise ValueError('Invalid calibration horizon or room count')
        if not np.isfinite(self.lower).all() or not np.isfinite(self.upper).all():
            raise ValueError('Nonfinite calibration envelope')
        if calibration['final_test_used']:
            raise ValueError('Final test must remain sealed')
        self.calibration = calibration

    def choose(self, ts, temp, last_temp, observed, outdoor, solar):
        if native(ts) > 25:
            return np.full(5, native(ts)), {'feasible': True, 'candidates': 0, 'predicted_risk': 0}
        probabilistic = self.scenarios(ts, np.where(np.isfinite(observed), observed, 1))
        # Five explicit stress trajectories: immediate persistent presence, one
        # for each thermal model. These have no assigned probability and do not
        # enter the expected energy objective.
        occ = np.concatenate([probabilistic, np.ones((len(self.coef), H, 5))])
        n_prob = len(probabilistic)
        models = np.r_[np.arange(n_prob) % len(self.coef), np.arange(len(self.coef))]
        actions, duration = candidate_actions()
        c, s = len(actions), len(occ)
        t = np.broadcast_to(temp, (c, s, 5)).copy()
        last = np.broadcast_to(last_temp, (c, s, 5)).copy()
        mass = np.broadcast_to(self.mass if self.mass is not None else temp, (c, s, 5)).copy()
        visit = np.broadcast_to(self.state.visit, (c, s, 5)).copy()
        conservative = visit.copy()
        peak = conservative.copy()
        empty = np.broadcast_to(self.state.empty, (c, s, 5)).copy()
        cost = np.zeros((c, s)); soft = cost.copy(); cumulative = cost.copy()
        invalid = np.zeros(c, dtype=bool)
        weather = weather_path(self.weather_history, ts, outdoor, solar, H)
        use_envelope = self.policy == 'recovery_budget'
        first = None
        for k in range(H):
            clock = ts + pd.Timedelta(minutes=5*k)
            base = native(clock)
            prefix = np.broadcast_to(np.clip(base + actions[:, k, :], 23.3, 29.4)[:, None, :], (c, s, 5))
            backup = recovery_setpoint(clock, t, visit, self.budget if self.policy != 'recovery_predictive' else .25)
            sp = np.where((k < duration)[:, None, None], prefix, backup)
            if base > 25:
                sp[:] = base
            if first is None:
                first = sp[:, 0].copy()
            o = np.broadcast_to(occ[:, k], (c, s, 5))
            f = (thermal_features(t, last, sp, o, *weather[k], clock, mass) - self.mean) / self.scale
            pred = np.einsum('csf,sof->cso', f, self.coef[models]) + self.intercept[models][None]
            invalid |= (np.abs(pred[:, :, :5]) > 2).any(axis=(1, 2)) | ~np.isfinite(pred).all(axis=(1, 2))
            nxt = t + np.clip(pred[:, :, :5], -2, 2)
            interval_temperature = (t + nxt) / 2
            inc = o * discomfort(interval_temperature) * DT_H
            lower = self.lower[k] if use_envelope else 0
            upper = self.upper[k] if use_envelope else 0
            bound_inc = o * envelope_discomfort(interval_temperature, lower, upper) * DT_H
            empty = np.where(o < .5, empty + 1, 0)
            visit = np.where(empty >= 2, 0, visit) + inc
            conservative = np.where(empty >= 2, 0, conservative) + bound_inc
            peak = np.maximum(peak, conservative)
            energy = np.maximum(pred[:, :, 5], 0)
            cost += tariff(clock) * energy
            if clock.dayofweek < 5 and 14 <= clock.hour < 18:
                cost += self.price_weight * .15 * energy
            soft += inc.sum(axis=2)
            cumulative += bound_inc.sum(axis=2)
            last, t = t, nxt
            mass += (t - mass) / 72
        risk = peak.max(axis=2)
        tail = np.sort(risk[:, :n_prob], axis=1)[:, -4:].mean(axis=1)
        arrival_risk = risk[:, n_prob:].max(axis=1)
        score = np.maximum(tail, arrival_risk)
        objective = cost[:, :n_prob].mean(axis=1)
        if self.policy == 'recovery_predictive':
            objective += self.budget * soft[:, :n_prob].mean(axis=1)
            feasible = ~invalid
        else:
            feasible = (score <= self.budget + 1e-9) & ~invalid
        if feasible.any():
            eligible = np.flatnonzero(feasible)
            best = eligible[np.argmin(objective[eligible])]
        elif (~invalid).any():
            eligible = np.flatnonzero(~invalid)
            # If the allowance is already exhausted, do not erase its history.
            # Minimize residual predicted exposure, with energy only as a tie-break.
            order = np.lexsort((objective[eligible], cumulative[eligible].mean(axis=1), score[eligible]))
            best = eligible[order[0]]
        else:
            command = recovery_setpoint(ts, temp, self.state.visit, .25 if self.policy == 'recovery_predictive' else self.budget)
            return command, {'feasible': False, 'candidates': c, 'all_models_invalid': True,
                             'predicted_risk': None, 'forecast_rooms_found': self.forecast_room_coverage}
        return first[best], {'feasible': bool(feasible.any()), 'candidates': c,
            'candidate_index': int(best), 'predicted_risk': float(score[best]),
            'predicted_arrival_risk': float(arrival_risk[best]),
            'predicted_objective': float(objective[best]),
            'invalid_model_candidates': int(invalid.sum()),
            'forecast_rooms_found': int(self.forecast_room_coverage),
            'envelope_enabled': bool(use_envelope), 'arrival_stress_scenarios': len(self.coef)}
