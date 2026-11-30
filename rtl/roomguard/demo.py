"""Run CPU training and an engineering integration experiment, not paper results."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
from .plant import RoomPlant, VirtualDevices, Faults, DT
from .learning import fit_model, features
from .control import PredictiveController, RuleController, CONTROL_START, CONTROL_END
from .fixed import q16, dot_q12, select_fixed
from .link import encode_frame, FrameReceiver

POLICIES = ['native', 'fixed', 'five_minute', 'feedback',
            'mean_model_mpc', 'ensemble_float', 'ensemble_fixed']


def rollout(model, policy, seed, fault, frames, trace=None):
    plant = RoomPlant(seed, variant=2)
    devices = VirtualDevices(seed + 100000, fault)
    receiver = FrameReceiver()
    if policy in POLICIES[4:]:
        ctl = PredictiveController(model, robust=policy != 'mean_model_mpc',
                                   fixed=policy == 'ensemble_fixed')
    else:
        ctl = RuleController(policy)
    energy, exposure = 0., np.zeros(2)
    active, moved, stale = 0, 0, 0
    peak = 0.
    sequence = 0
    for k in range(288):
        truth = plant.observe()
        o = devices.observe(truth)
        stale += int(o is None or o['age'] > 0)
        before = len(ctl.frames) if hasattr(ctl, 'frames') else 0
        proposed = ctl.choose(o)
        if not CONTROL_START <= truth['hour'] < CONTROL_END:
            assert not np.any(proposed), 'Policy exceeded common intervention window'
        if hasattr(ctl, 'frames') and len(ctl.frames) > before:
            packed = ctl.frames[-1]
            sequence += 1
            received = receiver.receive(encode_frame(sequence, k, packed), now=k)
            action, index = select_fixed(received['packed'])
            frames.append(dict(packed=packed, healthy=True, budget=200, minimum=1,
                               expected_action=action, expected_index=index))
        applied = devices.command(k, proposed)
        result = plant.step(applied)
        if trace is not None:
            row = dict(step=k, hour=truth['hour'], outdoor_c=truth['outdoor'],
                       sensor_age=-1 if o is None else o['age'],
                       native_setpoint_c=truth['setpoint'],
                       energy_kwh=result['energy_kwh'],
                       cumulative_energy_kwh=energy + result['energy_kwh'])
            for z in range(2):
                row.update({f'temperature_start_z{z}_c':truth['temperature'][z],
                            f'temperature_end_z{z}_c':plant.air[z],
                            f'mass_end_z{z}_c':plant.mass[z],
                            f'observed_z{z}_c':float('nan') if o is None else o['temperature'][z],
                            f'true_occupancy_z{z}':truth['occupancy'][z],
                            f'observed_occupancy_z{z}':float('nan') if o is None else o['occupancy'][z],
                            f'power_z{z}_kw':plant.power[z],
                            f'requested_z{z}_k':proposed[z],
                            f'applied_z{z}_k':applied[z],
                            f'exposure_z{z}_kh':result['exposure'][z],
                            f'cumulative_exposure_z{z}_kh':exposure[z] + result['exposure'][z]})
            trace.append(row)
        energy += result['energy_kwh']; exposure += result['exposure']
        active += int(np.count_nonzero(proposed))
        moved += int(np.count_nonzero(applied))
        peak = max(peak, plant.power.sum())
    return dict(policy=policy, seed=seed, energy_kwh=energy,
                zone0_exposure_kh=exposure[0], zone1_exposure_kh=exposure[1],
                requested_zone_minutes=active * 5, applied_zone_minutes=moved * 5,
                stale_observation_steps=stale, peak_kw=peak)


def prediction_check(model):
    rng = np.random.default_rng(5252)
    errors, quantized_errors, vectors = [], [], []
    clipped = 0
    weights = model.w.mean(0)
    for day in range(4):
        plant = RoomPlant(50000 + day, variant=2)
        offsets = np.zeros(2)
        for k in range(288):
            o = plant.observe()
            if k % 6 == 0:
                offsets = rng.choice([0, .5, 1, 2], size=2)
            phi = features(o['temperature'], o['outdoor'], o['solar'], o['occupancy'],
                           o['setpoint'] + offsets, o['power'])
            pred = np.einsum('zf,zfo->zo', phi, weights)
            qpred = np.zeros((2, 2))
            for z in range(2):
                for output in range(2):
                    x, w = [q16(v) for v in phi[z]], [q16(v) for v in weights[z, :, output]]
                    clipped += sum(not -8 <= v < 8 for v in [*phi[z], *weights[z, :, output]])
                    result = dot_q12(x, w)
                    qpred[z, output] = result / 4096
                    vectors.append(dict(x=x, weights=w, expected=result))
            plant.step(offsets)
            actual = np.stack([plant.air - o['temperature'], plant.power], axis=-1)
            errors.append(pred - actual)
            quantized_errors.append(qpred - pred)
    e, q = np.asarray(errors), np.asarray(quantized_errors)
    return dict(test_source='same synthetic fixture family, held-out seeds and variant',
                temperature_one_step_rmse_k=float(np.sqrt(np.mean(e[..., 0]**2))),
                power_one_step_rmse_kw=float(np.sqrt(np.mean(e[..., 1]**2))),
                fixed_minus_float_temperature_rmse_k=float(np.sqrt(np.mean(q[..., 0]**2))),
                fixed_minus_float_power_rmse_kw=float(np.sqrt(np.mean(q[..., 1]**2))),
                clipped_inputs_or_weights=clipped), vectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='results')
    parser.add_argument('--episodes', type=int, default=24)
    parser.add_argument('--test-days', type=int, default=4)
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model = fit_model(episodes=args.episodes)
    model.save(out / 'cpu_model.json')
    fit_seconds = time.monotonic() - start
    validation, mac_vectors = prediction_check(model)
    (out / 'mac_vectors.json').write_text(json.dumps(mac_vectors))
    frames, rows = [], []
    scenarios = {'ideal': Faults(), 'imperfect': Faults(noise_k=.03, bias_k=.02,
        drop_probability=.05, false_vacancy_probability=.10,
        false_presence_probability=.02, command_loss_probability=.05, delay_steps=1)}
    for name, fault in scenarios.items():
        for day in range(args.test_days):
            group = []
            for policy in POLICIES:
                r = rollout(model, policy, 90000 + day, fault, frames)
                r['scenario'] = name
                group.append(r)
            native = group[0]
            for r in group:
                r['saved_kwh'] = native['energy_kwh'] - r['energy_kwh']
                r['extra_kh'] = max(r[f'zone{z}_exposure_kh'] - native[f'zone{z}_exposure_kh'] for z in range(2))
                r['breach'] = int(r['extra_kh'] > .25)
                rows.append(r)
            print(f'Completed {name} scenario {day + 1}/{args.test_days}', flush=True)
    with (out / 'engineering_day_results.csv').open('w') as fp:
        writer = csv.DictWriter(fp, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = []
    for scenario in scenarios:
        for policy in POLICIES:
            selected = [r for r in rows if r['scenario'] == scenario and r['policy'] == policy]
            native = [r for r in rows if r['scenario'] == scenario and r['policy'] == 'native']
            summary.append(dict(scenario=scenario, policy=policy, days=len(selected),
                saved_kwh_per_day=float(np.mean([r['saved_kwh'] for r in selected])),
                savings_pct=100 * sum(r['saved_kwh'] for r in selected) / sum(r['energy_kwh'] for r in native),
                breaches=sum(r['breach'] for r in selected),
                applied_zone_minutes_per_day=float(np.mean([r['applied_zone_minutes'] for r in selected]))))
    with (out / 'engineering_summary.csv').open('w') as fp:
        writer = csv.DictWriter(fp, list(summary[0])); writer.writeheader(); writer.writerows(summary)
    (out / 'controller_frames.json').write_text(json.dumps(frames))
    record = dict(status='engineering_integration_demo_not_independent_building_validation',
        hardware_tested=False, original_a100_checkpoints_retrained=False,
        paper_results=False, common_request_window_hours=[CONTROL_START,CONTROL_END],
        delayed_application_may_extend_beyond_request_window=True,
        host=platform.platform(), python=platform.python_version(),
        numpy=np.__version__, model_training_seconds=fit_seconds,
        total_seconds=time.monotonic()-start, test_days_per_scenario=args.test_days,
        fault_scenarios={name:vars(f) for name, f in scenarios.items()},
        prediction_check=validation, controller_frames=len(frames), mac_vectors=len(mac_vectors))
    (out / 'run_metadata.json').write_text(json.dumps(record, indent=2) + '\n')
    own_outputs = ['cpu_model.json','mac_vectors.json','engineering_day_results.csv',
                   'engineering_summary.csv','controller_frames.json','run_metadata.json']
    hashes = {name: hashlib.sha256((out/name).read_bytes()).hexdigest() for name in own_outputs}
    (out / 'sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
