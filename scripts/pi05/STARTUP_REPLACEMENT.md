# Explicit cell454 startup-replacement supplement

The original recovery contract allows two submissions per cell. This reviewed
supplement explicitly permits **cell454 alone** to have **three total
submissions and at most two effective evaluation attempts**. The original
contract and both failure records remain unchanged; this is a disclosed budget
exception, not an assertion that all cells stayed within two submissions.

| Allocation | Observed outcome | Evaluation progress |
| --- | --- | --- |
| 202583_454 | Node4 memory guard killed startup, FAILED0:9 | Policy service never became ready; simulator evaluation did not start |
| 204843_454 | Watchdog stalled, FAILED124:0 | 33 episodes completed; seed20033 stopped after action7 |
| One explicit replacement | Recorded in the new immutable intent/receipt | Same checkpoint, seed20000, 50 episodes and frozen protocol |

The first allocation retained only an empty server log and two resource samples
showing1MiB/0% GPU use. It has no persistent `server-ready.json` or validated
`policy-info.json`. The frozen launch script cannot invoke the simulator until
those gates pass, and neither script removes the ready file. The proof binds the
exact gate source hashes, the original output inventory, and Slurm's memory-guard
record. Missing results alone would not suffice for this classification.

`startup_replacement.py` refuses altered history, a fourth submission, a budget
exception for another cell, mixed exception arrays, missing receipts and changed
evidence. It preserves all35 successful H50 cells and the old partial trajectories.
The replacement excludes node2 and node4 as a scheduling precaution; this does
not establish a device cause. Later whack-a-mole models retain the existing
node4 exclusion, four-allocation concurrency and original two-attempt budget.
No checkpoint, episode set, policy timing, simulator source or task threshold
changes. Low success rates never trigger retries.

Preparation requires all of array204843 to be terminal and its other12 cells to
have completed. The profile binds all35 reusable H50 cells, both failed
allocations, terminal accounting, prior placement review, frozen contract and
new wrapper SHA. Independent review must bind that exact profile before launch.
Each new intent/receipt records the actual command, supplement identity, and
SHA-256 hashes of both the sealed supplement and its independent review.

SIGTERM during long evidence validation or after intent persistence is checked
again before `sbatch`. The observer pauses; existing allocations are preserved.
A persisted intent without a receipt remains uncertain and is not resubmitted.

On exit, `startup-replacement-budget.json` reports the raw submission count,
effective-evaluation upper bound, preserved history and source hashes. An
uncertain submission produces an explicitly uncertain report without invented
counts. Final acceptance must bind the supplement, independent review, budget
audit and selected third attempt, alongside the original contract.

CPU validation includes the original two failing capability tests, budget and
evidence rejection tests, real SIGTERM delivery through the run wrapper, lost
receipt handling, and restart without duplicate submission. The separate
`diagnostics/ROTATION_STALL_PLAN.md` remains a plan; no diagnostic GPU was started
as part of this supplement.
