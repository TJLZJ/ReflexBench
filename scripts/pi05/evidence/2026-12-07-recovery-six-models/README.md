# Six-model recovery checkpoint — December 7, 2026

The missing conveyor H=50 / RTC / E=10 / seed=10000 cell completed as
`194443_141`, with exit code 0:0 in 33m16s. All 50 episodes and 50 videos passed
validation. The policy succeeded in 1/50 episodes (2%); its successful episode
took 67 control steps, or 2.68 seconds. Evaluation completion is distinct from
policy success.

The original `169449_141` directory remains intact. It timed out after four
hours, with its trace stalled at episode 10034, step 63. The replacement passed
that point and completed all requested seeds. Its exact native stall cause is
still unknown; this does not prove a simulator or driver defect was fixed.

The recovery code adds only outer supervision, process-group cleanup, resource
diagnostics, durable submission receipts, and explicit per-cell attempts.
Nine CPU tests passed locally and on Linux, including a real frozen child with
a TERM-ignoring descendant, startup grace, cancellation during child creation,
trace growth versus timestamp-only changes, and idempotent receipt replay.
An independent code review passed before the GPU job was submitted.

The unchanged strict aggregator accepted 35 original conveyor H=50 cells plus
the replacement cell. Across the six completed models this snapshot contains
162 cells / 8,100 episodes, with checkpoint identity, protocol, paired initial
states, unique seeds, and physical timing checked. SHA256 hashes cover each
selected cell's results, stats, initial states, trace, and 50 videos. Full
manifests remain in the recovery directory; compact route hashes are archived
in `acceptance.json`.

Independent runtime review passed: all 162 cells and 8,748 artifact hashes were
rechecked on the server; all 54 summary groups were recomputed from the 8,100
episodes and matched. Slurm accounting, old-directory preservation, and the 35
overlapping initial-state hashes were checked independently. Videos were checked
for presence, nonzero size, and hash integrity; not all 8,100 were decoded.

`summary.json` and `summary.csv` retain the task/H/E/mode grouping and all three
evaluation seeds. Successful completion time is control steps divided by 25 Hz;
failed episodes do not enter successful-time averages.

The remote `reflex-pi05-recovery` tmux controller remains active. Its frozen
scope is **15 trained models / 21,600 episodes**, including the six here. Nine
additional trained models will be evaluated when their checkpoint staging is
verified. Three untrained H=10 models remain paused and excluded. This snapshot
is not completion of the entire experiment.

Recovery state and live reports:
`/shared/public/jianzhongchen/ReflexBench/pi05/recovery-20261207`.
Code: commit `82d7cab399644f1bb6b3d948b469b7972ff56000`.
