# 2026-11-24 First exploration of the checkout

## Goal

Understand where the MQSC Orchestrator sits in the quantum-HPC stack and check
what can run on my Mac.

## What I ran

- Inspected upstream at commit `7dab0f3`, with the QC-AFQMC submodule at its
  recorded revision `3092e974`.
- Ran `tests/test_allocated_device.py` with host Python and pytest: 12 of 12
  cases passed. The fixture supplies a simulated controller response.
- Set up `.venv-quantum-hpc` with Python 3.13.18, Qiskit 2.6.2, Classiq 1.36.0,
  CUDA-Q 0.17.0, NumPy 2.5.5 and Matplotlib 3.11.2. Checked a Qiskit Bell state,
  the Classiq import, a Matplotlib plot and a 64-shot CUDA-Q CPU run.

## What I observed

- The host tests run without Slurm or a device.
- The QC-AFQMC demo needs Python 3.14 or newer and a Slurm deployment, so it
  does not run in this venv.

## What I inferred

- Slurm HRES owns local admission. The application resolves the actual grant and
  MQT Core compiles and runs through QDMI on that device. A provider owns its
  own queue.
- QRMI is the closest comparison. Its HRES plugin can manage a provider session
  around the job. The Orchestrator adds the wiring from grant through
  compilation, result reconstruction and classical continuation.

## Open questions

- Cluster execution is untested. The deployment needs a privileged Linux Docker
  host with cgroup v2, at least 8 CPUs and 24 GiB RAM.
