# Node4 memory-guard recovery

Array 202583 lost cells 452–463 during startup on node4. Slurm recorded
`FAILED`, exit `0:9`, and `memguard: node memory low (MemAvailable ...G), killed`.
These are externally killed allocations, not watchdog timeouts or policy scores.
The observer was paused and only still-pending cells 465–485 were held. Running
cells 450, 451 and 464 were preserved and completed normally.

`memguard_recovery.py` is a scheduler overlay. It does not edit the frozen v2
contract, evaluation, native reset, watchdog or aggregation code. Its profile
binds the exact failed job/index pairs, full accounting output, original failure
files and submission receipts, frozen code/contract hashes, and its own code SHA.
Only those sealed memory-guard failures receive the existing retry allowance:
at most two total attempts per cell. No synthetic watchdog result is created.

Placement is a separate reviewed action. The wrapper verifies each held job's
owner, command, contract comment, resources and original exclusions. It updates
only `ExcNodeList=node4`, reads back every change, then releases jobs individually.
Every mutation has an intent and receipt. An interruption or lost receipt blocks
automatic replay; a different exclusion is preserved by rejecting the action.
Running jobs are never modified. Future submissions explicitly pass
`--exclude=node4` and record the actual command, profile ID and wrapper SHA in
both submission intent and receipt.

The reviewed profile and operations live under the existing recovery root:
`/shared/public/jianzhongchen/ReflexBench/pi05/recovery-20261208-fk-v2`.
`node4-memguard-audit` preserves the pause/hold evidence. Earlier candidate
placement profiles remain separate; the active profile must have a matching
independent review before `--place` or `--run` can execute.

New scheduler failures outside the sealed set remain blocked. Unknown scheduler
responses, cancellation, changed evidence, mismatched resources, or uncertain
receipts do not grant extra attempts or change evaluation results.
