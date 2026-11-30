"""Package source and existing evidence; never convert fixture results to paper claims."""
import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import unittest
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result_dir = ROOT / 'results'
    rtl = json.loads((result_dir / 'rtl_verification.json').read_text())
    transport = json.loads((result_dir / 'transport_verification.json').read_text())
    demo = json.loads((result_dir / 'run_metadata.json').read_text())
    if rtl['status'] != 'passed' or transport['status'] != 'passed':
        raise RuntimeError('RTL evidence does not report success')
    required_markers = {
        'selector.log': f"PASS selector {rtl['selector_vectors']}",
        'mac.log': f"PASS MAC {rtl['mac_vectors']}",
        'guard.log': f"PASS integrated watchdog {rtl['integrated_watchdog_cycles']}",
        'formal_selector.log': 'SAT proof finished - no model found: SUCCESS!',
        'transport.log': 'PASS byte-stream transport:',
    }
    for name, marker in required_markers.items():
        if marker not in (result_dir / 'rtl' / name).read_text():
            raise RuntimeError('Missing verification evidence: ' + name)
    for name, expected in json.loads((result_dir / 'sha256.json').read_text()).items():
        if digest((result_dir / name).read_bytes()) != expected:
            raise RuntimeError('Demo output checksum mismatch: ' + name)
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
    tests = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (result_dir / 'python_tests.log').write_text(stream.getvalue())
    if not tests.wasSuccessful():
        raise RuntimeError(stream.getvalue())

    versions = {'python': platform.python_version()}
    for name, command in [('iverilog', ['iverilog', '-V']),
                          ('verilator', ['verilator', '--version']),
                          ('yosys', ['yosys', '-V'])]:
        proc = subprocess.run(command, capture_output=True, text=True, check=True)
        versions[name] = (proc.stdout + proc.stderr).strip().splitlines()[0]
    import numpy
    versions['numpy'] = numpy.__version__
    with (result_dir / 'engineering_day_results.csv').open() as fp:
        daily_count = sum(1 for _ in csv.DictReader(fp))
    sources = [p for directory in ['roomguard', 'rtl', 'tests', 'tools']
               for p in (ROOT / directory).rglob('*')
               if p.is_file() and p.suffix in {'.py', '.sv'}]
    source_hashes = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted(sources)}
    record = dict(packaged_at_utc=datetime.now(timezone.utc).isoformat(),
                  python_tests=tests.testsRun, python_status='passed',
                  tool_versions=versions, source_sha256=source_hashes,
                  engineering_daily_trajectories=daily_count,
                  independent_new_closed_loop_boptest=False,
                  physical_hardware_validated=False,
                  note='Packaging checks existing RTL logs and demo hashes; source and evidence are frozen together by the ZIP manifest. Rerun make verify after code changes.')
    (result_dir / 'package_validation.json').write_text(json.dumps(record, indent=2) + '\n')
    report = f'''ROOMGUARD CONTROLLER: IMPLEMENTATION AND VALIDATION
Evidence date: 22 November 2026

The release contains an executable CPU controller, synthesizable SystemVerilog
command supervisor, fixed-point predictor arithmetic, virtual sensors/actuators,
reproducible tests and an architecture diagram. It does not contain board-tested
hardware or new independent closed-loop building-control results.

COMPLETED CHECKS
Python regression tests: {tests.testsRun} passed.
RTL candidate-selection comparisons: {rtl['selector_vectors']:,} passed,
including {rtl['controller_trace_frames']:,} frames captured from controller runs.
RTL signed/saturating MAC comparisons: {rtl['mac_vectors']:,} passed,
including {rtl['archived_boptest_mac_vectors']:,} archived-building-model cases.
Integrated selection/watchdog sequence: {rtl['integrated_watchdog_cycles']} cycles passed.
Transport checks: {transport['packet_scenarios']} packet scenarios and
{transport['timeout_cases']} timeout cases passed.
Formal SAT proof: all-input combinational admission, selected-command consistency
and existence properties passed. This is not a proof of physical thermal comfort.
Verilator lint and generic Yosys synthesis passed. Technology mapping, FPGA timing,
board resources and measured power have not been established.

CPU AND BUILDING EVIDENCE
The engineering fixture produced {daily_count} daily trajectories covering seven
policies, four test seeds and two observation/command scenarios. All policies
use a common 14:00-18:00 request window. Those runs check integration only.
Training plus these fixture checks took {demo['total_seconds']:.2f} seconds on the
recorded local environment; this is not an estimate for BOPTEST experiment time.

Compact predictors were also fitted from archived commissioning traces of the
Chicago and Denver emulators. Their assessment is an offline, one-step check
using previously scored later-date records. Quantization exclusions and errors
are recorded in results/archived_prediction_summary.json. These checks do not
establish control performance, new independent replication, or field validation.

IMPLEMENTATION BOUNDARY
The optimizer and predictive rollout run on the CPU. The thermal loop uses the
Python integer selector. RTL is checked by replaying candidate frames and by
separate integrated transport/watchdog tests. The fixed-point predictor MAC is
tested separately and is not inside the current thermal control loop.

RESEARCH QUESTION
Can learned predictive control retain useful, sustained intervention while
limiting occupied temperature exposure when observations and commands are
imperfect? Does verified fixed-point supervision preserve those decisions with
an implementation benefit over a software or microcontroller supervisor?

NEXT VALIDATION
1. Freeze the development/test protocol and meaningful-benefit threshold.
2. Calibrate multi-step forecasts and native-shadow errors on development data.
3. Run fresh closed-loop independent-emulator tests, including recovery and
   continuous multi-day operation, with strong MPC and short-pulse baselines.
4. Run ablations for occupancy forecasts, margins, quantization and fault handling;
   assess savings, absolute/additional exposure, execution duration and fallback.
5. Select a board only for target-specific synthesis and later physical tests.

The architecture and source are ready for that experimental stage. Acceptance,
practical energy benefit and superiority to existing methods are not established.
The original manuscript has not been changed to incorporate these fixture runs.

REPRODUCTION
Start with README.txt and DESIGN.txt. Run make verify with a NumPy-enabled Python
and the tools listed in requirements.txt/README.txt. The optional archive-fit
target requires the original project traces, which are not included in this ZIP.
MANIFEST.sha256 covers every included file except the manifest itself.
'''
    expanded = result_dir / 'controller_evaluation/evaluation_metadata.json'
    if expanded.exists():
        extra = json.loads(expanded.read_text())
        report += ('\nEXPANDED SYNTHETIC EVALUATION\n'
                   f"{extra['new_daily_trajectories']} fresh-seed daily trajectories are recorded in "
                   'results/controller_evaluation/. These are still synthetic-fixture\n'
                   'results. See research_review/ for curves, source references and a proposed\n'
                   'successor design. The simpler controller saves more in all three tested\n'
                   'scenarios; the current ensemble is not demonstrated to be state of the art.\n')
    (ROOT / 'VALIDATION_REPORT.txt').write_text(report)

    selected = set(sources)
    for name in ['README.txt', 'DESIGN.txt', 'VALIDATION_REPORT.txt', 'LICENSE',
                 'THIRD_PARTY.txt', 'Makefile', 'requirements.txt',
                 'architecture.svg', 'architecture.png']:
        selected.add(ROOT / name)
    for directory in ['results', 'results_initial_absolute_budget']:
        for path in (ROOT / directory).rglob('*'):
            if not path.is_file() or path.suffix not in {'.json', '.csv', '.txt', '.log', '.vcd'}:
                continue
            if path.name.endswith('_netlist.json'):
                continue
            selected.add(path)
    for path in (ROOT / 'research_review').rglob('*'):
        if (path.is_file() and 'preview' not in path.parts
                and path.suffix in {'.txt','.json','.csv','.png','.svg','.pdf'}):
            selected.add(path)
    entries = {str(p.relative_to(ROOT)): p.read_bytes() for p in sorted(selected)}
    entries['MANIFEST.sha256'] = ''.join(
        f'{digest(data)}  {name}\n' for name, data in sorted(entries.items())).encode()
    target = Path(args.output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = 'RoomGuard_Controller/'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(prefix + name, data)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Corrupted ZIP member')
        for name, data in entries.items():
            if archive.read(prefix + name) != data:
                raise RuntimeError('Archive verification failed: ' + name)
    target.with_suffix('.zip.sha256').write_text(f'{digest(target.read_bytes())}  {target.name}\n')
    print(json.dumps(dict(archive=str(target), included_files=len(entries),
                         bytes=target.stat().st_size, python_tests=tests.testsRun,
                         verification='ZIP members and checksums verified'), indent=2))


if __name__ == '__main__':
    main()
