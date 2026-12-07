# Formal evaluation recovery

`recovery_dispatcher.py` is an outer supervisor. It does not change the frozen
evaluator, inference implementation, task code, action schedule, or seeds.
The December 7 recovery contract contains 15 already-trained models, 432 cells,
and 21,600 episodes. Three untrained H=10 models remain outside this contract.

On the 4090 Slurm development host, use the existing code checkout under
`~/Projects/ReflexBench`. Recovery state lives under
`/shared/public/jianzhongchen/ReflexBench/pi05/recovery-20261207`:

1. Place the immutable `planned-models.json` and original `state.json` there.
2. Run `python3 scripts/pi05/recovery_dispatcher.py --folder PATH --prepare`.
3. In remote tmux, run the same command with `--run` instead of `--prepare`.

The contract freezes model/checkpoint identities, matrix, evaluation protocol,
and supervisor source hashes. The independently verified `ready-models.json`
registry signals that new checkpoints are available; it cannot change their
identity. The controller first repairs original cell 141, then chooses any
ready model. It submits GPU work through Slurm with at most four parallel cells
and `--no-requeue`. Each attempt has a new job directory. Original artifacts
are retained and their SHA256 hashes are checked when aggregating results.

`summary.json` and `summary.csv` contain only complete models. The selected
per-cell attempts are recorded in `accepted-routes.json`; original and failed
attempts remain in `recovery-state.json`. A timeout is not a completed episode.
The supervisor allows 30 minutes for the first trace, then stops an attempt if
the trace does not grow for 10 minutes. Resource samples and process diagnostics
are stored under each attempt's `watchdog` directory. It terminates and reaps
the owned process group, including descendants. A stalled fresh cell may retry
once; the previously timed-out cell 141 gets one replacement attempt. Other
failures stop the dispatcher for inspection.

SIGINT/SIGTERM pauses the dispatcher and preserves submitted Slurm jobs; restart
it in tmux to reconcile those same attempts. To cancel GPU work deliberately,
use `scancel` on the recorded job ID. Cancelled work is not retried automatically.
If `sbatch` succeeds but its response is lost, durable intent prevents duplicate
submission. After checking Slurm's exact job name, comment, and array indices,
use `--folder PATH --reconcile SEQUENCE JOB_ID`, then restart. Never delete an
unresolved submission intent to bypass this check.

CPU regression command (local or development host; no GPU allocation):

```bash
PYTHONPATH=scripts/pi05 python3 -m unittest discover -s scripts/pi05/tests -p test_recovery.py
```

The initial stall's precise native-code cause remains unproven. The watchdog
contains that failure and retains evidence; a successful rerun does not prove
that a simulator or driver defect has been fixed.
