# Method and implementation scope

The original experiment uses two BOPTEST emulators with fixed occupancy schedules. Identical dates and initialization conditions are replayed under native operation, a cooling setback and pre-cooling. Event electricity reduction is compared with noon-to-noon electricity and scheduled-occupancy temperature exposure.

The newer controller uses real recorded binary presence from GlobalOB v6. Five Study 07 room series drive the People schedules of a relocated EnergyPlus 5ZoneAirCooled example. This is measured occupancy replay in a simulated building; the example is not calibrated to the monitored building. Binary presence multiplies assumed design counts [11, 5, 11, 5, 20].

At each decision the software observes current simulated temperature/weather and the last completed five-minute presence bin. Three frozen neural models predict 36 future five-minute presence probabilities from 24 past presence bins and calendar/duration features. No true future occupancy is supplied to the controller. Training occupancy sequences provide correlated scenarios, reweighted by forecast probabilities. Five bootstrap ridge models predict thermal response and HVAC electricity.

The predictive controller evaluates 126 finite plans over three hours, applies the first 15 minutes, then replans. Comparators share forecasts, thermal models and action limits. Native control is the example thermostat. Scenario control penalizes exposure. Episode-budget control screens predicted accumulated exposure during an occupied-room episode. Recovery-aware control additionally plans how to return to ordinary temperatures; an error-envelope branch was also evaluated.

Occupied exposure is the integral of temperature deviation outside the experimental 22–25 °C air-temperature band, counted only when presence is recorded. A room episode ends after two vacant five-minute bins and does not reset at midnight. It can include multiple or changing occupants. A threshold of 0.25 K·h could correspond to 0.5 K outside the band for half an hour; it is not a standard-defined comfort entitlement.

Independent analysis uses interval-mean temperature and raw EnergyPlus meter output, verifies actuator/presence readback, and retains event, full-period, recovery, gas and cost boundaries. PMV/PPD assume 0.5 clo, 0.1 m/s air speed and the example activity schedule. Illustrative electricity prices are 0.30 cost units/kWh on weekdays 14:00–18:00 and 0.15 otherwise.

The recovery comparison includes seven native initialization days, ten intervention calendar days with eight weekday events, and two additional native recovery days. Final test data beginning 24 February 2020 remain unused. The earlier development comparison is a different period and must not be pooled as an independent building.

The SystemVerilog prototype belongs to an earlier two-zone engineering design. CPU-generated candidate frames are replayed through message validation, integer selection and an independently clocked watchdog. Invalid or expired commands release the override to the native thermostat. The complete optimizer is not in RTL. These digital checks do not prove comfort or physical building safety. See `rtl_design.txt` for the detailed architecture and tested properties.
