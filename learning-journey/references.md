# References

Papers, tools and documentation collected while learning the MQSC Orchestrator.
Update the status column as I read. Status values: **to read**, **skimmed**,
**read**.

## Orchestrator and the Munich Quantum Software Stack

| Source                                                                                                                                                                        | Why it matters                                             | Status   |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | -------- |
| [The Munich Quantum Software Stack](https://arxiv.org/abs/2509.02674)                                                                                                         | Overview of the stack the Orchestrator deploys             | to read  |
| [Standardizing Access to Heterogeneous Quantum Backends: A Case Study on Cloud Service Integration with QDMI](https://arxiv.org/abs/2603.05138)                               | QDMI for cloud providers, the remote side of the handoff   | read     |
| [Practical HPCQC Integration with QDMI: A Real-Hardware Case Study with IQM Systems](https://arxiv.org/abs/2604.19869)                                                        | QDMI on real hardware at an HPC site                       | to read  |
| [MQSC Orchestrator repository](https://github.com/munich-quantum-software/orchestrator)                                                                                       | Upstream project. First inspected at commit `7dab0f3`      | read     |
| [MQSC Orchestrator documentation](https://mqsc-orchestrator.readthedocs.io/latest/)                                                                                           | Rendered docs for deployment, architecture and operations  | skimmed  |
| [MQSC announcement: NVIDIA HRES and the Orchestrator](https://mq.sc/news/2026-11-16_nvidia-hres-mqsc-orchestrator/)                                                           | Public context for the release                             | skimmed  |
| [QDMI project](https://github.com/Munich-Quantum-Software-Stack/QDMI)                                                                                                         | The device interface specification                         | skimmed  |
| [MQT Core DDSIM device](https://mqt.readthedocs.io/projects/core/stable/qdmi/ddsim_device.html)                                                                               | The reference simulator used in all tests                  | skimmed  |
| [Patrick Hopf's publications](https://www.cda.cit.tum.de/team/hopf/publications/)                                                                                             | Check for further related papers                           | to read  |

## Agents on HPC systems

| Source                                                                                                         | Why it matters                                                                     | Status   |
| -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | -------- |
| [Towards Efficient HPC Systems for Agents: Challenges and Opportunities](https://arxiv.org/abs/2609.38723)     | Measured agent workloads on a production HPC cluster. Sections III and IV first    | skimmed  |

## Scheduling quantum resources

| Source                                                                                                                                                                            | Why it matters                                                    | Status  |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- | ------- |
| [Integrating QPUs into Supercomputing Centers Using Slurm HRES Plugins](https://developer.nvidia.com/blog/integrating-qpus-into-supercomputing-centers-using-slurm-hres-plugins/) | NVIDIA blog comparing the QDMI and QRMI HRES plugins              | skimmed |
| [Slurm HRES](https://slurm.schedmd.com/hres.html)                                                                                                                                 | The scheduling mechanism itself                                   | skimmed |
| [Slurm `sbatch` options](https://slurm.schedmd.com/sbatch.html)                                                                                                                   | Resource requests and dependencies                                | skimmed |
| [QRMI Slurm HRES plugins](https://github.com/qrmi-community/slurm-hres-plugins)                                                                                                   | Closest comparison: provider session lifecycle around a Slurm job | to read |
| [Pasqal Slurm, QRMI and Warden training lab](https://github.com/pasqal-io/slurm-qrmi-warden-hpc-training)                                                                         | Hands-on QRMI stack with a mock QPU (SPANK plugin, not HRES)      | to read |
| [IBM Quantum execution modes](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/execution-modes)                                                                          | What a provider session means on IBM                              | to read |
| [Bull Qaptiva Access](https://www.bull.com/en/products/quantum-computing/qaptiva-access-server)                                                                                   | Central job routing server                                        | to read |
| [Jülich JADE deployment](https://www.fz-juelich.de/en/news/archive/press-release/2025/jade)                                                                                       | Qaptiva, Slurm and Pasqal at an HPC centre                        | to read |
| [ParTec and Quantum Machines QBridge flyer](https://par-tec.com/wp-content/uploads/2024/04/QBridge-general-flyer-web.pdf)                                                         | Controller-level time slicing of QPU access                       | to read |
| [QBridge announcement](https://par-tec.com/introduce-qbridge/)                                                                                                                    | Product context                                                   | to read |
| [Amazon Braket Hybrid Jobs](https://docs.aws.amazon.com/braket/latest/developerguide/braket-jobs.html)                                                                            | Managed hybrid jobs with QPU priority                             | to read |
| [Amazon Braket local simulator](https://docs.aws.amazon.com/braket/latest/developerguide/braket-send-to-local-simulator.html)                                                     | Free local comparison route                                       | to read |
| [Amazon Braket local job mode](https://docs.aws.amazon.com/braket/latest/developerguide/braket-hybrid-job-decorator.html)                                                         | Local packaging; can still target paid devices                    | to read |
| [NVIDIA CUDA-Q](https://developer.nvidia.com/cuda-q)                                                                                                                              | Quantum kernel programming, not scheduling                        | to read |
| [myQLM](https://myqlm.github.io/01_getting_started/%3Amyqlm%3Alicense.html)                                                                                                       | Free Qaptiva programming environment                              | to read |
| [Qiskit Community QCSC Prefect](https://github.com/qiskit-community/qcsc-prefect)                                                                                                 | Workflow orchestration for quantum-centric supercomputing         | to read |
| [QCSC Prefect SQD example](https://github.com/qiskit-community/qcsc-prefect/blob/main/algorithms/open_loop/sqd/README.md)                                                         | A hybrid chemistry workflow built on it                           | to read |
| [Sample-based quantum diagonalization (SQD)](https://arxiv.org/abs/2405.05068)                                                                                                    | The science behind that example                                   | to read |

## QC-AFQMC science

Cited by the pinned upstream Amazon Braket example that the H₂ demo uses.

| Source                                                                                                                                | Why it matters                                 | Status  |
| ------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | ------- |
| [Huggins et al., Unbiasing fermionic quantum Monte Carlo with a quantum computer](https://www.nature.com/articles/s41586-021-04351-z) | The original QC-AFQMC method                   | to read |
| [Wan et al., Matchgate shadows for fermionic quantum simulation](https://arxiv.org/abs/2207.13723)                                    | The shadow protocol behind `measurements.json` | to read |
| [Upstream example folder](../demos/qc-afqmc/upstream/examples/hybrid_quantum_algorithms/Quantum_Monte_Carlo_Chemistry/)               | Notebooks and the full reference list          | to read |
