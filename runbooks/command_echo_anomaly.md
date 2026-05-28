# COMMAND_ECHO_ANOMALY

## Symptoms
Unexpected spikes or oscillations in command echo telemetry (e.g., C-1, C-3 channels). This usually manifests as a series of high-frequency variations immediately following a ground station command uplink.

## Root Causes
1. Noise in the RF uplink causing command packets to be partially corrupted and retried.
2. The onboard command processor is experiencing high CPU load, leading to delayed or out-of-order execution echoes.
3. Buffer overflow in the command receiving queue.

## Recommended Operator Actions
1. Review the most recent command uplink logs to verify packet integrity and signal-to-noise ratio (SNR) at the ground station.
2. Monitor onboard CPU utilization and memory buffers.
3. Throttle the rate of command uplinks during periods of high processing load.
