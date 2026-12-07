# ReflexBench completed evaluation snapshot

Final independent acceptance **passed**. `RESULTS.md` presents all 144 conditions
as 48 side-by-side Sync/Async/RTC rows; its rates, counts and success-time means
were checked against every JSON row without filtering.

This snapshot covers the 15 trained models: **144 conditions, 432 seed cells,
21,600 episodes**. A condition is task × H × inference mode × execution horizon
E, evaluated using three seed blocks of 50 episodes. The selected result for
each cell contains its complete original episode set. Failed or partial attempts
are preserved at their original remote paths but are not mixed into the selected
cell's policy metrics.

The three untrained H10 models for ball throwing, rolling-ball interception and
rotating-peg insertion remain paused and excluded. This is completion of the
15-model evaluation scope, not completion of the original 18-model plan.

## Files and identities

- `summary.json` and `summary.csv`: 144 condition-level result rows, including
  success rate and successful completion time. JSON also retains per-seed
  statistics and Wilson confidence intervals. Time is simulation steps / 25 Hz;
  it is distinct from wall-clock GPU job duration.
- `accepted-routes.json`: each cell's selected directory and artifact hashes.
- `recovery-state.json`: complete observer state and immutable attempt histories.
- `aggregation-protocols.json`: explicit protocol-group provenance.
- `startup-replacement-budget.json`: the disclosed cell 454 exception and final
  submission audit, bound to the complete state.
- `snapshot-sha256.json`: hashes of the copied snapshot files.
- `contract.json`, `final-acceptance.json`, and `independent-audit/`: the frozen
  contract, independently signed-off acceptance and its stage/final audit evidence.

The large stage-14/15 audit JSON files are stored as deterministic gzip archives.
Decompression reproduces the exact independently sealed bytes and SHA-256 named
in the acceptance; `independent-audit/compression-manifest.json` records both
sizes and the uncompressed hashes. Remote originals were not modified.

The final acceptance SHA-256 is
`d59dbc034ddb9f5980803c29cde31ee7da2cc9470669d22ea9157f55308d3291`.
Independent verification covers all 23,328 artifact hashes: 1,944 final-tail
files were freshly hashed and 21,384 previously verified files were reused only
after unchanged size/mtime/ctime/device/inode and digest gates were rechecked.
All 144 condition statistics and 900 task/seed initial-state groups were
independently verified. The historical audit covers 19 arrays and 474 job cells,
including quarantined and failed attempts. Videos were counted and hashed,
not decoded. Acceptance verifies the frozen results and recovery provenance;
it does not claim the native stall root cause was repaired.

The recovery contract is
`bec3295041917778fff266e1f69438aaff469e70c108d6c08a10064861dd143f`.
Ten inherited models (14,400 episodes) retain original protocol
`33864740cc65faade66e8b1fe4dce25fd28c30b059b1c44b46e241ea2c235cb7`.
Two rotation and three whack models (7,200 episodes) use protocol
`36ff69529e7e86a161bb7150d762199ba87e8e0e63da15b64c9c01864ff7cd09`.
Every row retains its actual protocol ID. Each task's H/mode/E initial-state
pairing is strict; the old unpaired rotation run is quarantined and excluded.

## Recovery accounting

Cell 454 has an explicit, independently reviewed supplement: three total
submissions and at most two effective evaluation attempts. Its first allocation
was killed by the node4 memory guard before the policy readiness gates permitted
evaluation. Its second allocation stalled after 33 completed episodes. The one
authorized replacement, 206477_454, completed all 50 episodes. Both original
failures remain unchanged; no fourth submission is permitted. All other cells
remain within the original two-submission limit. This is a disclosed budget
exception, not a claim that all cells used at most two submissions.

The supplement profile SHA-256 is
`cd369526220d4cc4a6810c0d03a4fcaa3fb4b2270de6c9af9d6dd985f66dfb8f`;
its independent review SHA-256 is
`0c08af00c28b783adb1a93d1f0513405cc629cdeffd448d97eac5e0ae42eadfa`.
The final budget audit has status `verified`, state `complete`, raw count 3,
effective count upper bound 2, and no other cell above two submissions.

The v2 run retains twelve memory-guard startup failures and two native watchdog
stalls as allocation failures. They are separate from episodes legitimately
reaching a task time limit. Node exclusions were scheduling precautions; the
recorded stalls do not establish a specific native function or hardware cause.
The isolated native replay plan was not executed as part of this recovery.

Whack H10/H30/H50 completed all 18/27/36 cells on their first submissions. Their
Slurm array wall times were 33.3/36.0/50.6 minutes. Aggregated success counts were
741/900, 883/1,350 and 962/1,800; these pool different configured E sets and should
not be interpreted as a controlled H-only comparison.

Remote provenance:
`/shared/public/jianzhongchen/ReflexBench/pi05/recovery-20261208-fk-v2`.
Raw trajectories, initial states and videos remain on the shared server; raw
videos are not included in Git. The observer completed and its tmux session
exited naturally, with no active jobs in its seven arrays.
