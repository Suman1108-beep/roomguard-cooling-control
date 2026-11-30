"""Small CPU-trained ensemble of action-conditioned thermal and power models.

The student is deliberately simple and can export a quantized linear predictor.
It is new CPU training, not a reuse or verification of the old A100 checkpoints.
"""
import json
from pathlib import Path
import numpy as np
from .plant import RoomPlant, DT, nominal_setpoint


def features(t, outdoor, solar, occupancy, setpoint, power):
    t = np.asarray(t)
    return np.stack([np.ones_like(t), (outdoor - t) / 10,
                     (t[..., ::-1] - t) / 5,
                     np.broadcast_to(solar / 1000, t.shape),
                     np.broadcast_to(occupancy, t.shape),
                     np.maximum(t - setpoint + .15, 0),
                     np.broadcast_to(power, t.shape)], axis=-1)


def fit_model(seed=77, episodes=24, members=5):
    rng = np.random.default_rng(seed)
    xx, yy, bins = [], [], np.zeros((48, 2))
    for day in range(episodes):
        plant = RoomPlant(seed * 100 + day, variant=day % 2)
        x, y = [], []
        offset = np.zeros(2)
        for k in range(288):
            o = plant.observe()
            if k % 6 == 0:
                offset = rng.choice([0., .5, 1., 2.], size=2)
            phi = features(o['temperature'], o['outdoor'], o['solar'], o['occupancy'],
                           o['setpoint'] + offset, o['power'])
            plant.step(offset)
            x.append(phi)
            y.append(np.stack([plant.air - o['temperature'], plant.power], axis=-1))
            bins[k // 6] += o['occupancy'] / 6
        xx.append(np.array(x)); yy.append(np.array(y))
    coeff = []
    for _ in range(members):
        ids = rng.integers(0, episodes, episodes)
        x, y = np.concatenate([xx[i] for i in ids]), np.concatenate([yy[i] for i in ids])
        weights = []
        for z in range(2):
            a = x[:, z]
            normal = np.einsum('ni,nj->ij', a, a) + .1 * np.eye(a.shape[1])
            target = np.einsum('ni,nj->ij', a, y[:, z])
            coefficient = np.linalg.solve(normal, target)
            if not np.isfinite(coefficient).all():
                raise ValueError('Non-finite fitted model')
            weights.append(coefficient)
        coeff.append(weights)
    result = dict(coefficients=np.array(coeff).tolist(), occupancy=(bins / episodes).tolist(),
                  seed=seed, training_episodes=episodes, training_steps=episodes * 288,
                  training_source='synthetic_two_zone_engineering_fixture',
                  horizon_error_margin_k=.15,
                  margin_status='engineering_assumption_not_calibrated_coverage',
                  model_type='bootstrapped_action_conditioned_ridge', feature_count=7)
    return LearnedModel(result)


class LearnedModel:
    def __init__(self, data):
        self.data = data
        self.w = np.asarray(data['coefficients'])
        self.occupancy = np.asarray(data['occupancy'])

    def save(self, path):
        Path(path).write_text(json.dumps(self.data, indent=2) + '\n')

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def step(self, t, outside, solar, occupancy, sp, power, member=None):
        w = self.w.mean(0) if member is None else self.w[member]
        phi = features(t, outside, solar, occupancy, sp, power)
        prediction = np.einsum('...zf,zfo->...zo', phi, w)
        return t + np.clip(prediction[..., 0], -.8, .8), np.clip(prediction[..., 1], 0, 3)

    def occupancy_forecast(self, hour, observed, steps=12):
        forecast = []
        for k in range(steps):
            base = self.occupancy[int(((hour + k * DT) % 24) * 2)]
            weight = np.exp(-k / 3)
            forecast.append(weight * np.asarray(observed) + (1 - weight) * base)
        return np.asarray(forecast)
