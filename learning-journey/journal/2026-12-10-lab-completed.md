# 2026-12-10 Lab notebook completed

## Goal

Work through [the lab](../Orchestrator_Lab.ipynb) end to end: Bell recap, device
allocation, queueing and the H₂ handoff.

## What I ran

All cells on a Mac CPU. Controller replies were simulated with the notebook's
stand-in. No Slurm cluster or QDMI device was contacted.

## What the lab demonstrates

- **Allocation.** The running job's grant wins over the application default. A
  conflicting explicit choice, a missing grant or a pending job makes the
  resolver stop. It fails closed instead of silently using another device.
- **Queueing.** DDSIM has two slots shared by both QANs. With both held, a third
  Bell job waits even with free CPUs. Getting counts and releasing a slot can
  happen at different times.
- **H₂ handoff.** Only the measure job requests a device slot. It writes
  `measurements.json`. The propagate job starts through `afterok`, reads that
  file and runs four MPI ranks on compute nodes without quantum access.

## My observations

- …

## Open questions

- To rerun propagation twice from the same measurements, what should be recorded
  to prove both runs used the same input? Would a separate input path help, or
  are self-contained result directories preferred?
- Next step: run E1 to E3 on a suitable Linux host.
