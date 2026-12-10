# Journal

Dated notes on what I tried, what I learned and what is still open. Keep what I
ran separate from what I inferred by reading. Label simulated results as
simulated.

## Entries

| Date       | Entry                                                                |
| ---------- | -------------------------------------------------------------------- |
| 2026-11-24 | [First exploration of the checkout](2026-11-24-first-exploration.md) |
| 2026-12-10 | [Lab notebook completed](2026-12-10-lab-completed.md)                |

## Planned experiments

| ID  | Experiment                                | Needs                                 | Status          |
| --- | ----------------------------------------- | ------------------------------------- | --------------- |
| E1  | Bell job on DDSIM through Slurm           | Linux host, 8 CPUs, 24 GiB, cgroup v2 | blocked on host |
| E2  | Two held slots, third Bell job waits      | Same host, upstream `test_core()`     | blocked on host |
| E3  | H₂ smoke run, then rerun propagation only | Same host                             | blocked on host |
| E4  | Diagnose a pending hybrid job from traces | Labeled traces, can start offline     | idea            |

For each run record the host, software revisions, configured capacity, workload,
queue wait and execution time separately. One short run supports learning, not a
performance claim.

## Entry template

```markdown
# YYYY-MM-DD Title

## Goal

## What I ran

## What I observed

## What I inferred

## Open questions
```
