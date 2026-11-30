# Third-party sources

The top-level MIT licence applies to the team's original software. It does not override external terms.

- `controller/data/building/5ZoneAirCooled.epJSON` is converted from the EnergyPlus 26.2.0 example. Its bundled licence is retained in `EnergyPlus_LICENSE.txt`.
- `ASHRAE_IWEC_LICENSE.txt` records the weather archive terms. The EPW, DDY and converted design-day data are not distributed.
- GlobalOB and ROBOD metadata identify their source versions and repository licence statements. Raw records are not distributed. The GlobalOB repository/website licence discrepancy is documented in the source inventory.
- BOPTEST emulators and their runtime are downloaded from pinned upstream locations, not bundled. Retain the notices included in the FMUs. BOPTEST v0.9.0 licence: https://github.com/ibpsa/project1-boptest/blob/v0.9.0/license.md
- Original BOPTEST reference trajectories are generated simulation results and contain scheduled, not measured personal, occupancy.
- Python, numerical libraries, PyTorch, EnergyPlus, FMPy, Icarus Verilog, Verilator and Yosys retain their own licences. No dependency binaries are bundled.

The neural checkpoints are this project's fitted models. They include NumPy objects and require loading as trusted project artifacts; verify their checksums before loading. Do not use an unrestricted checkpoint loader on untrusted files.
