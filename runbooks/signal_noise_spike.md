# SIGNAL_NOISE_SPIKE

## Symptoms
Brief, high-amplitude spikes in otherwise stable telemetry. The spike usually resolves within 1-3 time steps, but maximum values far exceed the mean + 5*std threshold.

## Root Causes
1. Single Event Upset (SEU) caused by cosmic radiation passing through the sensor electronics.
2. Electromagnetic interference (EMI) from a neighboring subsystem powering on or off.
3. Bit flip in the telemetry packet during downlink.

## Recommended Operator Actions
1. Correlate the timestamp with any commanded power transitions on neighboring subsystems (e.g., turning on a transmitter).
2. Check parity/checksum logs for the downlink to rule out transmission errors.
3. If it's an isolated spike, no direct action is required (likely a transient SEU). Log the event and continue monitoring.
