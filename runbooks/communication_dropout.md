# COMMUNICATION_DROPOUT

## Symptoms
Sudden loss of telemetry values on radio/communication channels (e.g., D-1). Value drops to absolute zero or background noise floor levels.

## Root Causes
1. Antenna pointing error causing the high-gain antenna to miss the ground station.
2. Ground station weather degradation (e.g., heavy rain attenuation for Ka-band).
3. Local oscillator failure in the transceiver.

## Recommended Operator Actions
1. Verify ground station weather and receiving equipment status.
2. Check attitude telemetry to confirm the spacecraft was pointing correctly at the earth station.
3. If pointing is correct and weather is clear, attempt to establish a link using the low-gain omnidirectional antenna on S-band.
