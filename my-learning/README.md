# My learning: the MQSC Orchestrator

My personal workspace for learning how the MQSC Orchestrator turns a hybrid
quantum-classical calculation into scheduled HPC jobs. This folder lives only in
my fork. It is not part of the upstream project.

| File                                             | What it holds                                        |
| ------------------------------------------------ | ---------------------------------------------------- |
| [Orchestrator_Lab.ipynb](Orchestrator_Lab.ipynb) | Interactive lab, from a Bell circuit to H₂ and SQD   |
| [setup/](setup/README.md)                        | Reproducible `.venv-quantum-hpc` Python 3.14 setup   |
| [journal/](journal/README.md)                    | Dated notes, experiments and open questions          |
| [references.md](references.md)                   | Papers, tools and documentation I have come across   |

Open the notebook with the `.venv-quantum-hpc` kernel. Its setup cell finds the
repository root from this folder, so the code cells read the real sources.

## What the system does

A scientist submits a calculation that needs quantum measurements halfway
through. Slurm decides when and where each part runs. The quantum part runs on a
quantum access node (QAN) that holds a grant for a specific device. The
classical continuation runs later on ordinary compute nodes and reads the saved
measurements from shared storage.

### Components and data flow

```mermaid
flowchart TD
    user(["Scientist"])

    subgraph login["Login node"]
        submit["sbatch measure.sh<br/>sbatch --dependency=afterok propagate.sh"]
    end

    subgraph ctl["Slurm controller"]
        sched["Scheduler<br/>partitions, queue, dependencies"]
        hres["HRES resource catalogue<br/>resources.yaml: device to QAN layer, slot count"]
        lua["Lua callback hres_qdmi.lua<br/>periodic maintenance"]
        probe["QDMI health probe<br/>bounded by timeout"]
        lua --> probe
        probe -- "admission open or closed" --> hres
        hres --> sched
    end

    subgraph qan["Quantum access node: measure job"]
        resolve["allocated_device.py<br/>read licenses_allocated once"]
        app["run.py measure<br/>PennyLane shadow circuits"]
        core["MQT Core<br/>compile for the granted device"]
        driver["Core QDMI driver"]
        resolve --> app --> core --> driver
    end

    subgraph devices["QDMI device implementations"]
        ddsim["DDSIM simulator<br/>reference, credential-free"]
        provider["Provider device<br/>IQM, IBM, Amazon Braket, Pasqal<br/>disabled in the reference catalogue"]
    end

    subgraph storage["Shared storage /jobs"]
        meas[("measurements.json<br/>counts, signed permutations,<br/>molecule, device identity")]
        out[("summary.json, results.npz,<br/>energies.png")]
    end

    subgraph compute["Classical compute nodes: propagate job"]
        r0["MPI rank 0<br/>build trials, gather walkers"]
        rn["MPI ranks 1..3<br/>propagate their walkers"]
        r0 <--> rn
    end

    acct[("SlurmDBD accounting<br/>state, timing, allocated resources")]

    user --> submit --> sched
    sched -- "grant: device slot on a QAN" --> resolve
    driver --> ddsim
    driver -.-> provider
    ddsim -- "counts" --> driver
    app -- "write" --> meas
    sched -- "start after measure succeeds" --> r0
    meas -- "read" --> r0
    r0 -- "write" --> out
    sched --> acct
```

### One H₂ run, step by step

```mermaid
sequenceDiagram
    autonumber
    actor U as Scientist
    participant S as Slurm controller + HRES
    participant Q as QAN: measure job
    participant D as QDMI device (DDSIM)
    participant F as Shared /jobs
    participant C as Compute nodes: propagate job

    U->>S: sbatch measure.sh (--licenses=mqt.ddsim.default:1)
    U->>S: sbatch propagate.sh (--dependency=afterok:measure)
    Note over S: Job waits until a DDSIM slot is free<br/>and the probe reports admission open
    S->>Q: Start job with granted device slot
    Q->>S: Query own job record (licenses_allocated)
    Note over Q: Grant wins. Conflict, missing grant<br/>or pending job means stop (fail closed)
    Q->>Q: Build shadow circuits, compile with MQT Core
    Q->>D: Submit one QDMI job
    D-->>Q: Counts
    Q->>F: measurements.json
    Q-->>S: Exit 0, slot released
    S->>C: Dependency satisfied, start 4 MPI ranks
    C->>F: Read measurements.json
    C->>C: Reconstruct trial, propagate walkers
    C->>F: Energies and summary
    U->>S: sacct for timing and resources
```

### Who owns which decision

| Question                                | Owner                                        |
| --------------------------------------- | -------------------------------------------- |
| May this job use the device locally?    | Slurm controller via HRES and the QDMI probe |
| Which device did this job get?          | The controller's `licenses_allocated` record |
| How is the circuit compiled and run?    | MQT Core and its QDMI driver                 |
| When does a remote QPU execute it?      | The provider's own queue, outside Slurm      |
| When does the classical stage start?    | Slurm `afterok` dependency                   |
| What data does the classical stage use? | `measurements.json` on shared storage        |

An HRES grant gives local admission only. It does not reserve remote QPU time or
authorize cloud access. The reference deployment runs every role as a container
on one host, so it shows the wiring and says nothing about scaling.

## Terms

### Cluster and scheduling

| Term                                            | Meaning here                                                                                                        |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| HPC, cluster, node                              | High-performance computing. A cluster groups machines, each called a node.                                          |
| Login node                                      | Where users submit work. Holds application files and user credentials.                                              |
| Compute node, classical node                    | Runs classical work, such as walker propagation.                                                                    |
| QAN                                             | Quantum access node. Runs compilation and QDMI execution and can reach a quantum device.                            |
| Slurm, controller                               | The workload manager and the service that tracks jobs and resources and makes scheduling decisions.                 |
| Partition                                       | A group of eligible nodes with scheduling rules. Here `quantum` for QANs and `compute` for classical nodes.         |
| Job, step, task, allocation                     | A scheduled unit of work, a launch inside it, one process, and the resources granted to the job.                    |
| `sbatch`, `srun`, `squeue`, `scontrol`, `sacct` | Submit a script, launch a job step, inspect the queue, query controller state, read accounting records.             |
| `#SBATCH` line                                  | A resource request written inside the job script.                                                                   |
| `afterok` dependency                            | Start a job only after another job finished successfully. Controls timing, not data transfer.                       |
| SlurmDBD, accounting                            | Persistent record of job state, timing and allocated resources. Records local allocations, not remote device usage. |
| Spack                                           | Builds the pinned native stack from source: Slurm with HRES, MQT Core and the provider QDMI devices.                |
| Slurm Compose cluster                           | The containerized reference cluster used for local integration tests.                                               |

### Quantum resource access

| Term                        | Meaning here                                                                                                     |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| HRES                        | Hierarchical Resources. Slurm ties a named resource to node layers and limits concurrent grants.                 |
| Layer                       | A group of nodes that can reach a resource, for example `quantum` with `qan[1-2]`.                               |
| Slot, count                 | One unit of permitted concurrent access. DDSIM has two slots here. Says nothing about qubits.                    |
| `--licenses`                | The Slurm request syntax for the configured resource in this checkout. No software purchase involved.            |
| `licenses_allocated`        | The controller's record of what the running job actually received. The only source for device selection.         |
| Requested vs. granted       | A job can request several devices. Only the grant counts. A different explicit choice is rejected.               |
| Admission                   | Whether HRES lets new jobs take the resource. A busy device still admits, because a provider can queue work.     |
| Maintenance callback, probe | The Lua hook runs a bounded QDMI health probe every cycle and opens or closes admission.                         |
| Fail closed                 | On missing or ambiguous information, stop instead of falling back to a default device.                           |
| QPU, provider               | Quantum hardware, and the organization that operates it and runs its own job queue.                              |
| QDMI                        | Quantum Device Management Interface. A common C interface to discover devices, submit programs and get results.  |
| QDMI driver, device         | The driver loads device implementations. Each device handles validation, transport and results.                  |
| DDSIM                       | MQT's decision-diagram simulator, exposed as a QDMI device. Used for all credential-free tests.                  |
| MQT Core                    | Munich Quantum Toolkit Core. Compiler collection, QDMI driver and adapters for Qiskit and PennyLane.             |
| Compilation target          | The device model used for compilation. Must match the device that executes.                                      |
| OpenQASM                    | A text format for circuits. The Bell test submits it directly through QDMI.                                      |
| Remote job ID               | The provider's identifier for an accepted submission. Kept so an ambiguous outcome is never resubmitted blindly. |

### The QC-AFQMC science

| Term                          | Meaning here                                                                                                 |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------ |
| QC-AFQMC                      | Quantum-classical auxiliary-field quantum Monte Carlo. Quantum data improves a classical energy estimate.    |
| Trial state                   | An approximate wavefunction that guides the classical random walk.                                           |
| Walker                        | One random trajectory in the Monte Carlo propagation.                                                        |
| Imaginary-time propagation    | Evolving walkers so that the ground-state contribution dominates over time.                                  |
| Classical shadow              | A compact classical description of a quantum state built from randomized measurements.                       |
| Matchgate shadow              | A shadow protocol suited to fermions. Uses random signed permutations of orbitals.                           |
| Signed permutation            | The random basis change applied before each shadow measurement. Saved with the counts.                       |
| Overlap                       | The quantity walkers need from the trial. Reconstructed from shadows by upstream `QTrial`.                   |
| H₂, STO-3G, bond length       | The default molecule, a minimal basis set, and its geometry (0.75 Å by default).                             |
| Hartree–Fock, FCI             | A mean-field reference energy, and the exact energy within the basis. Used as sanity references.             |
| Hartree                       | The atomic unit of energy. The smoke test accepts results within 0.25 hartree of FCI.                        |
| MPI, rank                     | Message Passing Interface, and one process's ID. Rank 0 builds trials and gathers walker results.            |
| `--smoke`, default, `--full`  | Workload sizes. Smoke checks integration only. Convergence needs a separate study.                           |
| Seeds                         | Quantum sampling uses `--seed`. Propagation uses fresh OS entropy, by design.                                |

### Comparable systems

| Term                                | Meaning here                                                                               |
| ----------------------------------- | ------------------------------------------------------------------------------------------ |
| QRMI HRES plugin                    | IBM and community plugin. Can acquire and release a provider session around the Slurm job. |
| Bull Qaptiva Access                 | A central server that queues and routes work to QPUs or emulators.                         |
| ParTec and Quantum Machines QBridge | Shares physical QPU time in fine slices at the controller level.                           |
| Amazon Braket Hybrid Jobs           | AWS-managed classical instance with priority access to the selected QPU.                   |
| NVIDIA CUDA-Q                       | A programming and compilation framework for quantum kernels, not a scheduler.              |

### Tooling

| Term                            | Meaning here                                                                                    |
| ------------------------------- | ----------------------------------------------------------------------------------------------- |
| Fixture, mock, integration test | Prepared test data, a stand-in for a dependency, and a check of several parts running together. |
| venv, kernel                    | An isolated Python installation, and the process that runs notebook cells.                      |
| uv, nox                         | The Python package manager and the task runner used for lint, tests and docs.                   |

## Upstream sources

[Architecture](../docs/architecture.md) · [QC-AFQMC showcase](../docs/afqmc.md)
· [SQD demo](../demos/sqd/README.md) · [Deployment](../docs/deployment.md) ·
[Operations](../docs/operations.md) · [Providers](../docs/providers.md) ·
[Validation](../docs/validation.md)
