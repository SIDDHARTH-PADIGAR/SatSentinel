# VOLTAGE_OSCILLATION

## Symptoms
High-frequency oscillations in voltage telemetry channels (e.g., E-1, S-1). The zero-crossing rate is extremely high, and the signal appears "fuzzy" or unstable.

## Root Causes
1. Instability in the power converter's feedback loop.
2. Degradation of filter capacitors on the power bus.
3. Solar array string arcing.

## Recommended Operator Actions
1. Switch to the redundant power converter immediately to prevent damage to sensitive instruments.
2. Analyze the frequency of the oscillation. If it matches the switching frequency of the converter, capacitor degradation is highly likely.
3. Keep the affected power string isolated until ground engineers can run detailed diagnostics.
