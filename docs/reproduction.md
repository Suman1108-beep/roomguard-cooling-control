# Reproduction guide

Run commands from the repository root. Python 3.11/3.12 is recommended; the exact macOS package versions used for local checks are recorded in `provenance/tested-macos-environment.txt`. A GPU is not needed for the demonstration or verification.

## Install the Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py verify
```

Windows activation: `.venv\Scripts\activate`. Each runner creates a new timestamped output folder. Check `status.json` and the logs. A failed run raises an error rather than silently returning archived results.

`verify` checks released-file hashes, recomputes savings and the primary comparison criterion from the aggregate table, balances the event-day energy decomposition, and runs the 11 controller and 13 RTL-reference Python tests. It does not independently recompute the full archived raw plant traces; those are a separate input.

## SystemVerilog command supervisor

Install the HDL tools on the host:

```bash
# macOS with Homebrew
brew install icarus-verilog verilator yosys

# Debian/Ubuntu alternative
sudo apt-get install iverilog verilator yosys
```

Then:

```bash
python run.py rtl
```

Open `outputs/rtl_*/report.html`. The raw waveform is `source/results/rtl/transport.vcd`. Icarus simulates the digital design, Verilator checks lint, and Yosys checks selector properties and performs generic synthesis. Fresh synthetic engineering controller frames are compared with the Python integer reference. The optional historical BOPTEST MAC vectors are not automatically added by this portable runner, so its vector count differs from the earlier configured Mac demonstration.

This is a command-supervisor verification, not a physical FPGA test and not a live Verilog/EnergyPlus co-simulation. The earlier synthetic engineering fixture uses two zones; the newer EnergyPlus controller uses five.

## Five-zone controller

Install [EnergyPlus 26.2.0](https://github.com/NatLabRockies/EnergyPlus/releases/tag/v26.2.0) for your OS/architecture. Set the engine directory, containing the executable and `pyenergyplus/`:

```bash
export ENERGYPLUS_ROOT="/path/to/EnergyPlus-26.2.0"
```

The repository excludes raw occupancy, IWEC weather and converted design-day data. Their source links, versions, licence statements and checksums are documented separately. There are two input setup routes.

### Existing local research workspace

```bash
python scripts/import_local_inputs.py --workspace "/path/to/existing-project-workspace"
python run.py controller
```

The importer expects `work/visit_controller/` inside that workspace. It verifies four archived input hashes before copying them into git-ignored paths. It refuses to replace different existing files. This route uses the original frozen occupancy-probability cache and requires no PyTorch installation for the plant run.

### Fresh checkout with upstream archives

Obtain the **575,425,455-byte GlobalOB v6 database ZIP, file 34066322** from [the versioned repository](https://doi.org/10.6084/m9.figshare.16920118.v6). This is the database ZIP, not the separate Raw Datasets ZIP. Obtain `AUS_VIC.Melbourne.948660_IWEC.zip` from [the EnergyPlus weather distribution](https://energyplus-weather.s3.amazonaws.com/southwest_pacific_wmo_region_5/AUS/AUS_VIC.Melbourne.948660_IWEC/AUS_VIC.Melbourne.948660_IWEC.zip), under its supplied ASHRAE terms.

```bash
python -m pip install -r requirements-forecast.txt
python scripts/prepare_external_inputs.py --globalob-zip "/path/to/ASHRAE Global Occupant Behavior Database.zip" --weather-zip "/path/to/AUS_VIC.Melbourne.948660_IWEC.zip"
python run.py controller
```

The preparation script checks archive/source hashes, reads Study 07 using the same missing-data and chronological rules, excludes final-test records, converts design days using EnergyPlus, and reconstructs the causal forecast probabilities on CPU from three checksum-verified project checkpoints. It does not retrain or use future presence labels. The regenerated cache is a subset for the later development period, so its file hash is intentionally different from the archived full cache. The output is git-ignored. An interrupted preparation may leave partial ignored inputs; preserve or remove only those generated inputs before retrying.

### What runs and what to inspect

`controller` performs native, scenario, episode-budget and recovery-aware runs with common initialization (5–12 February 2020), one intervention day (12 February), and two subsequent recovery days. It runs `controller/src/verify_run.py` for every case and independently checks paired initialization in the comparison. Open the generated `report.html`, `summary.csv`, `status.json`, `*_verification.log`, and each run's `eplusout.err`.

The one-day demonstration is not expected to reproduce the eight-event saving percentage. The larger saved comparison used 12 scored days and eight events. Report the result belonging to the run shown.

## Original BOPTEST one-day replay

The pinned models are Linux x86-64 FMUs. Docker/Podman with Linux amd64 support is suitable on other hosts:

```bash
docker build --platform linux/amd64 -t roomguard-boptest experiments/original_boptest
docker run --rm --platform linux/amd64 -v "$PWD/experiments/original_boptest:/study" roomguard-boptest python run_original_day.py --site bestest
```

Use `--site office` for Chicago. The build installs dependencies; the first run downloads hash-pinned FMUs and an isolated legacy Fortran runtime. On a compatible Linux host, install `experiments/original_boptest/requirements-linux.lock` in a separate environment and run `python run.py original --site bestest`.

The script runs native, setback and pre-cooling branches with common initialization, verifies a complete finite time grid, calculates event/full-day results, and compares full trajectories with archived references. Outputs and `verification.json` are in `experiments/original_boptest/runs/`. This original study has scheduled occupancy and must be presented accordingly.

## Notebook and deeper reproduction

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/Controller_Results.ipynb
```

The executed notebook explains the studies and inspects released tables. It clearly labels historical evidence versus fresh verification. Full-group raw reanalysis is supported by `controller/src/analyze_recovery.py --group /path/to/recovery_v2 --out /path/to/new-analysis` and `controller/src/analyze_benchmark.py`; raw groups must be separately available. Raw trace archives are not attached to this public release because they incorporate externally licensed inputs.

Training code is `controller/src/train_forecast.py`; preprocessing is `controller/src/prepare_data.py`. Rebuilding training partitions or retraining creates a new experiment, not a byte-identical replacement for archived evidence. Keep the final test sealed until the method and evaluation plan are frozen.
