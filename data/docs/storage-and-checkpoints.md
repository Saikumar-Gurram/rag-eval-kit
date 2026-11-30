# Storage and Checkpoints

Training jobs on Helios write checkpoints to the shared object store. This document explains retention, quotas and recovery.

## Checkpoint retention

By default the platform keeps the 5 most recent checkpoints for each job, plus one checkpoint per day for the last 14 days. Older checkpoints are deleted by the nightly cleanup job at 02:00 UTC.

Teams can pin a checkpoint to keep it indefinitely with `helios-ckpt pin <checkpoint-id>`. Pinned checkpoints count against the team quota.

## Quotas

Each team has a default storage quota of 200 TB. At 90 percent of quota the team receives an alert; at 100 percent, new checkpoint writes fail and running jobs keep their last successful checkpoint. Quota increases are requested through the capacity planning form and are reviewed weekly.

## Disk full on a node

Local NVMe scratch disks are wiped when a job ends. If a node's scratch disk passes 95 percent usage during a job, the job is paused and the owner is notified. Clear space with `helios-ctl scratch-clean <node>`, which removes files older than 24 hours from finished jobs only.
