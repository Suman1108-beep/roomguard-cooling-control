# Data sources, versions and licences

The inventory distinguishes inputs to the current controller from the original study, historical work and planned collection. A pending licence or version is not silently treated as verified. Raw external records and IWEC weather are excluded from this repository.

## Current controller study

| Source | Version / identifier | Use | Licence record |
|---|---|---|---|
| [ASHRAE Global Occupant Behavior Database](https://doi.org/10.6084/m9.figshare.16920118.v6) | v6; studies 07, 10 and 30 | Current occupancy forecasting; five Study 07 rooms replayed in the plant | CC BY 4.0 in versioned Figshare metadata; website states ODbL 1.0. Discrepancy unresolved. |
| [ROBOD: Room-level Occupancy and Building Operation Dataset](https://doi.org/10.6084/m9.figshare.19234530.v7) | v7; five room series | External forecast evaluation; no training or calibration on ROBOD | CC BY 4.0 in versioned Figshare metadata |
| [EnergyPlus engine and 5ZoneAirCooled example](https://github.com/NatLabRockies/EnergyPlus/releases/tag/v26.2.0) | 26.2.0; build 4bd7a1f26f | Independent simulated building and HVAC plant, relocated to Melbourne | EnergyPlus bundled BSD-style licence with additional naming clause; third-party notices apply |
| [Melbourne IWEC weather](https://energyplus-weather.s3.amazonaws.com/southwest_pacific_wmo_region_5/AUS/AUS_VIC.Melbourne.948660_IWEC/AUS_VIC.Melbourne.948660_IWEC.zip) | AUS_VIC.Melbourne.948660_IWEC.zip; EPW SHA-256 4329aef9b48dd7da2ba6f93b5882c73368d7f29022ec72f953495b95f2c221cf. | Typical meteorological year and design days for current controller; not actual 2020 weather | Archive includes ASHRAE_Copyright_and_IWEC_License.txt, with single-machine use and redistribution restrictions. Weather is not bundled here. |

## Original study, earlier work and planned collection

| Source | Version / identifier | Use | Licence record |
|---|---|---|---|
| [BOPTEST Chicago office and Denver BESTEST air](https://github.com/ibpsa/project1-boptest/tree/v0.9.0) | Release v0.9.0; multizone_office_simple_air and bestest_air; model checksums in linux_original/setup_emulators.py. | Original paper: simulated plant, weather, setpoints and occupancy schedules; no team-measured occupancy. | Revised BSD 3-clause with an additional improvements paragraph. Retain model and bundled third-party notices. |
| Synthetic reduced-order building generator (archived project source) | Frozen transfer_study.py, risk_study.py, representation_source.py and protocols in the verified archive. | Original paper: source training/calibration; generated data, not observed rooms. | Team original code: MIT. This does not relicense external models or datasets. |
| [Berkeley Lab HIL4DF / FLEXLAB](https://github.com/LBNL-ETA/HIL4DF/tree/6fb3b30543ad7e1ffea8a4b131d88c7c752d32d2) | Commit 6fb3b30543ad7e1ffea8a4b131d88c7c752d32d2; HIL2021_x1a.csv and HIL2021_x1b.csv; Git blob checks in get_flex.py. | Original paper: separate historical measured paired-cell comparison; not RoomGuard hardware. | Repository License.txt: BSD-style redistribution conditions plus improvements clause. No separate data-only grant was established in this check. |
| [KIT experimental-building data](https://doi.org/10.5281/zenodo.21157950) | Release v1 identified in earlier project README; record 21157950. Exp1_tot.csv, Exp2_tot.csv and Metadata.json have publisher MD5 checks. | Earlier forecasting/transfer pilot; separate from the main BOPTEST evaluation. | Licence not reverified in this demonstration; recover the record-specific licence before redistributing data. |
| [RIoT building telemetry](https://doi.org/10.25835/gqhuoyjd) | Source manuscript cites Petrescu and Rellermeyer, DOI 10.25835/gqhuoyjd. Exact downloaded revision not recovered in this demo. | Earlier student-provided temperature-forecast work; not input to the main paired BOPTEST experiment. | Pending verification from the team’s original download record. |
| KETI room sensor data | Source manuscript cites Hong, Gu and Whitehouse, AISTATS 2017. Exact download URL/version not recovered. | Earlier external temperature-forecast check; not input to the main paired BOPTEST experiment. | Pending verification from the original dataset download. |
| [CU-BEMS and earlier ASHRAE-related material](https://doi.org/10.1038/s41597-020-00582-3) | CU-BEMS source manuscript DOI 10.1038/s41597-020-00582-3. Earlier “ASHRAE” references are insufficient to identify a competition dataset/version. | Earlier project documents; actual use in any separate training run must be confirmed. Neither is used in this demonstration. | Not verified for the earlier files in this demonstration. |
| Room 215 / VI/106 field data | No team-collected measurements in the audited experiment package. | Planned CPVS hardware and dataset. | No dataset licence yet; collection, consent/access and release terms remain to be agreed. |

## Generated outputs and assumptions

Building temperatures, power, energy, PMV/PPD and control traces in the current study are simulated. Public binary presence drives assumed design headcounts. Illustrative electricity prices are 0.30 cost units/kWh during weekday 14:00–18:00 and 0.15 otherwise; they are not a real utility tariff. No team-collected Room VI/106 measurements are included.

The team’s original Python and SystemVerilog code is MIT licensed. That licence does not relicense any external input. Saved GlobalOB and ROBOD licence metadata are in `provenance/`; EnergyPlus and IWEC terms are retained in `third_party/`.
