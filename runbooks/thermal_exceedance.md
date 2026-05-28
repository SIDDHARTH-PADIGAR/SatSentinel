# THERMAL_EXCEEDANCE

## Symptoms
A gradual drift upwards in thermal sensors (e.g., T-1, T-4) exceeding normal operational thresholds. The linear regression trend will show a consistent positive slope over a long duration (drift).

## Root Causes
1. Failure of an active cooling mechanism (e.g., cryocooler or thermal louvers).
2. The spacecraft attitude has shifted, exposing a radiator to direct solar heating.
3. Unusually high power dissipation from onboard electronics adjacent to the sensor.

## Recommended Operator Actions
1. Check the current spacecraft attitude and sun-angle relative to the radiator panels.
2. Verify the status of active cooling loops and louvers.
3. If necessary, command the spacecraft to a sun-safe attitude to allow cooling.
4. Power down adjacent non-critical instruments to reduce internal heat generation.
