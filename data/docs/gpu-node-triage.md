# GPU Node Triage Runbook

This runbook covers first response for GPU compute nodes in the Helios training fleet. Helios nodes have eight GPUs each, connected over PCIe Gen5 switches.

## Detecting a degraded GPU

A GPU is considered degraded when the health agent reports more than 3 correctable ECC errors per hour, or any uncorrectable ECC error. Uncorrectable ECC errors always require the node to be drained before any other step.

The health agent publishes a `gpu_health` metric every 30 seconds. A value of 0 means healthy, 1 means degraded and 2 means failed.

## First response steps

1. Drain the node with `helios-ctl drain <node>` so the scheduler stops placing new jobs on it. Running jobs get 15 minutes to checkpoint before they are preempted.
2. Collect a diagnostic bundle with `helios-ctl diag <node>`. The bundle includes kernel logs, PCIe link state and GPU telemetry for the last 24 hours.
3. Run the GPU burn-in test with `helios-ctl burnin <node> --duration 20m`.
4. If the burn-in passes, return the node to service with `helios-ctl undrain <node>`. If it fails, open a hardware ticket with the diagnostic bundle attached.

## PCIe link errors

A PCIe link that trains at a lower width than x16 or a lower speed than Gen5 is a link degradation. The most common cause is a poorly seated riser card. Reseat the riser before replacing the GPU; reseating resolves about 60 percent of link degradations.

If the same slot degrades twice within 30 days, replace the PCIe switch board rather than the GPU.

## Thermal throttling

GPUs begin thermal throttling at 87 degrees Celsius. If more than two GPUs on one node throttle at the same time, suspect the cooling module rather than the GPUs, and check coolant flow rate. Normal coolant flow is between 1.8 and 2.2 litres per minute per node.
