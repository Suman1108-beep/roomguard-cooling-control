# Review deliverables and research status

Status is based on the preserved project evidence as of 30 November 2026. A requirement marked partial is not claimed complete.

## Immediate deliverables

| Requirement | Available material | Status / remaining action |
|---|---|---|
| Set up emulators, run one simulation day, run verification | `experiments/original_boptest/`; `run.py controller`; reproduction guide and archived verification | Implemented; each team member must personally run and explain the method. Uploading a repository is not the live demonstration. |
| All data sources: name, version or link, licence | `docs/data_sources.md`, `docs/data_sources.json` | Prepared; unresolved historical provenance and the GlobalOB licence discrepancy are explicitly identified. |
| Short disclosure of AI tools and their uses | `docs/ai_use_statement.md` | Prepared; authors should add any additional tools they used. |
| Confirm the review and provide two or three meeting slots | No message has been sent by this repository | Team action; choose genuine available times and reply separately. |

## Seminar scope

Present the original Chicago/Denver work as a **simulation study of cooling demand response: event-window versus full-day energy**. It uses simulator occupancy schedules. The newer recorded-occupancy controller study is a separate extension and must be introduced as such. Neither study establishes a physical installation or measured energy saving in the team's rooms.

## Journal requirements

| Requested correction or addition | Current evidence | Status |
|---|---|---|
| Correct occupant-centric claims | Original scheduled-occupancy study separated from new recorded-presence replay; no personal comfort claims | Corrected in this repository; full manuscript still needs a consistent audit |
| Cite earlier rebound/accounting findings, including Kini 2025, Guo 2024 and Meimand 2024 | Rebound is treated as established prior art | Exact three papers and verified DOIs must be matched to the supplied literature, then cited in the journal draft |
| Event peak, two-hour recovery peak and time-of-use cost | Recovery/development CSVs contain 5-minute peaks, two-hour rebound and illustrative TOU cost | Computed for new controller study; tariff is a declared scenario, not an actual utility bill |
| Pre-cooling, event and recovery energy | Recovery `paired_event_days.csv`; development energy decomposition | Computed, with remaining hours retained so totals balance |
| Exposure thresholds 0.10, 0.25, 0.50, 1.00 K·h | Breach columns in both comparison tables; broader budget sweep in development study | Computed; not all thresholds imply equally feasible control |
| Explain relationship with ASHRAE 55 | Experimental band/threshold clearly labelled; assumed-input PMV/PPD reported | Partial: a defensible standard-based interpretation is still required; 0.25 K·h is not an ASHRAE 55 limit |
| Real occupancy inputs | GlobalOB v6 studies 07/10/30; five Study 07 rooms replayed in EnergyPlus; ROBOD external forecast evaluation | Implemented in new simulation study; no team field data or individual comfort votes |
| Another weather year and broader building validation | One typical-year Melbourne weather file for new controller; two earlier BOPTEST models in separate study | Outstanding; rooms, forecast datasets and repeated trajectories do not count as extra independent control buildings/weather years |
| Two literature-based pre-cooling comparators | Fixed setback and pre-cooling engineering rules are available | Partial: two faithful published-rule implementations still need selection and validation |
| PMV/PPD alongside temperature exposure | Aggregate metrics in comparison CSVs, calculated from EnergyPlus outputs | Computed with declared assumptions; no measured comfort survey |
| Standard journal sections; 8,000–9,000 words | Development reports and extended abstract provided | Outstanding: these files are not a completed 8,000–9,000-word journal manuscript |
| Incorporate OCC_Literature_Survey_Tables.xlsx | Not established by the current release | Outstanding |
| 40–60 relevant references, each DOI verified | Current focused reference list | Outstanding; do not pad or invent citations |
| Journal target | Journal of Building Performance Simulation; Building Simulation as alternative | Target only; no submission or acceptance claimed |

## Hardware commitment

The Room VI/106 component list with costs is due **15 December 2026** in the review request. A verified bill of materials, installation, data collection and field validation remain outstanding. The SystemVerilog prototype has simulation and generic synthesis checks; a board, pin constraints, timing closure and integration into the new thermal-control loop remain separate tasks.

