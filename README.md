# RoomGuard: cooling demand response and occupancy-aware control

Reproducible building simulations, controller comparisons and a SystemVerilog command-supervisor prototype. The research evaluates electricity use during a cooling intervention **and after normal operation resumes**, alongside temperature exposure while rooms are occupied.

## Start here

| Read or run | Location |
|---|---|
| Required review materials and outstanding work | [Review checklist](docs/review_checklist.md) |
| Sources, versions, links and licences | [Data-source inventory](docs/data_sources.md) |
| Research and writing assistance | [AI-use statement](docs/ai_use_statement.md) |
| What the controller does | [Method and scope](docs/method.md) |
| All comparison cases, including unsuccessful variants | [Results](docs/results.md) |
| Installation and simulation commands | [Reproduction guide](docs/reproduction.md) |
| Interactive explanation and result tables | [Results notebook](notebooks/Controller_Results.ipynb) · [HTML view](reports/Controller_Results.html) |
| Current research reports | [Reports](reports/) |
| Current extended abstract text | [Abstract](manuscript/extended_abstract/) |

## Quick verification

Use Python 3.11 or 3.12. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py verify
```

On Windows, activate with `.venv\Scripts\activate` instead. This command checks released-file hashes, result-table arithmetic, the declared comparison criterion, and controller/RTL-reference unit tests. It **does not rerun EnergyPlus**. A nonzero exit indicates failure. Results are saved in a fresh `outputs/verification_*` directory.

## Run the SystemVerilog prototype

Install Icarus Verilog, Verilator and Yosys, then run:

```bash
python run.py rtl
```

This generates a fresh synthetic engineering fixture, compares RTL decisions with the Python reference, exercises invalid packets and timeouts, checks selector properties, and performs generic synthesis. It does not need a GPU, external occupancy data or a physical board. Output folders preserve earlier executions.

## Run the five-zone controller

Install EnergyPlus **26.2.0**, acquire the external inputs under their own terms, and follow [the input setup instructions](docs/reproduction.md#five-zone-controller). Then:

```bash
export ENERGYPLUS_ROOT="/path/to/EnergyPlus-26.2.0"
python run.py controller
```

Four fresh runs compare native, scenario, occupied-episode-budget and recovery-aware control on one intervention day, with two subsequent recovery days. The runner also independently verifies the simulation clock, recorded presence and commanded setpoints. This small demonstration is distinct from the completed eight-event experiment.

## Run the original BOPTEST study

The original Chicago/Denver models use Linux x86-64 FMUs. A container setup and reference trajectories are included:

```bash
docker build --platform linux/amd64 -t roomguard-boptest experiments/original_boptest
docker run --rm --platform linux/amd64 -v "$PWD/experiments/original_boptest:/study" roomguard-boptest python run_original_day.py --site bestest
```

The script downloads hash-pinned emulators, runs a common 48-hour initialization followed by a scored day under three actions, and compares the outputs with archived references. Use `--site office` for Chicago. This study uses scheduled occupancy and is described as a cooling demand-response simulation study.

## Main recorded result and limitations

The later occupancy-aware development experiment used one five-zone EnergyPlus example, public recorded binary presence, eight event dates and two recovery days. Recovery-aware control at service weight 6 saved **6.186% of scored HVAC electricity** relative to native operation, reduced event electricity by **16.997 kWh**, and had no occupied-room episodes above the chosen 0.25 K·h exposure threshold.

The episode-budget comparator saved **6.593%**, so the recovery controller is not uniformly better. **No new recovery variant passed the predeclared joint-improvement comparison** against the primary scenario baseline. All 13 cases, including failed research hypotheses, are included in the tables. These are development results, not final held-out or field results.

The RTL supervisor is a separate earlier seven-candidate design. It did not drive the five-zone experiment. Physical-board operation, integration with that controller, additional weather years and the Room VI/106 measurements remain outstanding. The temperature band and degree-hour thresholds are experimental measures, not an ASHRAE 55 compliance certification.

## Licence and provenance

The team's original software is [MIT licensed](LICENSE). External datasets, EnergyPlus models and weather retain their own terms; see [third-party notices](third_party/README.md). Raw occupancy records and restricted IWEC weather are not redistributed here. Own trained checkpoints and aggregate results are included. The released paper text is a draft; author and submission metadata remain to be confirmed.
