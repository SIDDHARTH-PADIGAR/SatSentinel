# POWER_BUS_DROPOUT

## Symptoms
A sudden, significant drop in the telemetry values for power bus sensors (e.g., P-1, P-2). The signal typically drops well below the moving average and may hit a near-zero or zero floor. 

## Root Causes
1. Intermittent short circuit in the power distribution unit (PDU).
2. Temporary eclipse shading over solar arrays causing sudden battery drain.
3. Faulty telemetry sensor failing to report the correct voltage.

## Recommended Operator Actions
1. Verify satellite position to confirm if the spacecraft has entered an eclipse phase.
2. Cross-reference redundant power sensors on the same bus to isolate sensor failure vs. actual power loss.
3. If confirmed power loss, switch non-essential subsystems to standby mode to conserve battery.
4. If sensor failure is suspected, schedule a sensor recalibration during the next ground pass.
