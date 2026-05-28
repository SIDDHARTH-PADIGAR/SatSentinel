# PAYLOAD_DATA_CORRUPTION

## Symptoms
Randomized, non-physical values appearing in science payload channels (e.g., S-1). The statistics show a massive increase in standard deviation and sudden erratic jumps.

## Root Causes
1. Overheating of the science payload data processor.
2. Solid State Recorder (SSR) block corruption.
3. Faulty cabling or connection between the instrument and the main data bus.

## Recommended Operator Actions
1. Check payload thermal sensors. If exceeding limits, power down the instrument immediately.
2. Command the instrument to output a known test pattern to verify data bus integrity.
3. If the test pattern is corrupted, the bus or cabling is faulty. If the test pattern is clean, the sensor itself is likely damaged.
