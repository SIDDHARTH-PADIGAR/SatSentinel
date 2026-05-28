# ATTITUDE_DRIFT

## Symptoms
Slow oscillations or a steady drift in attitude determination sensors (e.g., A-1, A-2). The signal diverges slowly from the expected zero-point or normal sinusoidal pattern.

## Root Causes
1. Reaction wheel saturation requiring a momentum dump.
2. Star tracker temporarily blinded by Earth albedo or a bright celestial body.
3. Gyroscope bias drift that has not been recently calibrated.

## Recommended Operator Actions
1. Check reaction wheel speeds. If approaching saturation limits, schedule a magnetic torquer momentum dump.
2. Verify star tracker status and ensure at least two valid star solutions are being tracked.
3. Uplink a new gyroscope bias calibration matrix if the drift persists.
