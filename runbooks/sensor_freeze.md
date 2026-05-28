# SENSOR_FREEZE

## Symptoms
The telemetry signal becomes entirely static, maintaining exactly the same value across consecutive time steps. The standard deviation over the anomaly window drops to near zero.

## Root Causes
1. The analog-to-digital converter (ADC) interface has locked up.
2. The onboard data handling (OBDH) system is failing to poll the sensor.
3. The sensor itself has physically failed and is outputting a stuck digital value.

## Recommended Operator Actions
1. Send a command to soft-reset the analog-to-digital converter interface.
2. Check OBDH polling logs to ensure the task responsible for reading the sensor is still active.
3. If a soft reset fails, power-cycle the instrument payload on the next available communication pass.
