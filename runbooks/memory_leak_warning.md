# MEMORY_LEAK_WARNING

## Symptoms
A slow, continuous increase in memory utilization metrics or related subsystem telemetry (e.g., E-1, E-13).

## Root Causes
1. Software memory leak in an onboard background task.
2. Failure to flush telemetry buffers prior to downlink.
3. File system fragmentation on the solid-state recorder (SSR).

## Recommended Operator Actions
1. Identify which specific software task is allocating the most memory.
2. Attempt to gracefully restart the offending task without rebooting the entire OBDH.
3. If memory reaches critical limits, prepare to perform a full system reboot to clear RAM.
