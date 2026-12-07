# Scheduler recovery evidence (not final policy results)

Array 202583 cells 452–463 were killed at startup on node4. All twelve have
Slurm state FAILED, exit 0:9, and the explicit memory-guard comment in
`accounting.json`. No watchdog failure was synthesized. These allocation
failures are distinct from an episode reaching its normal task time limit.

The observer was paused; pending cells 465–485 were held. The already-running
450, 451 and 464 were preserved and completed with 0:0. After independent code
and evidence review, all 21 held jobs had only their node exclusion changed to
node4, with all exclusions read back before any job was released. The profile
does not permit changes to owner, command, resources or prior other exclusions.

`profile.json` freezes the exact twelve failures, original output/receipt hashes,
v2 contract identity and wrapper SHA. `review.json` binds the reviewed profile.
`placement-verified.json` binds the 42 mutation intents and 42 receipts retained
at their original remote paths. Earlier candidate profiles are retained under
separate directories and were never used to release jobs.

The original maximum of two attempts per cell remains in effect. Future
submissions explicitly exclude node4 and include the placement profile ID,
wrapper SHA and actual command in both intent and receipt. Missing receipts,
unknown failures, cancellation and changed evidence remain blocked.

Remote evidence:
`/shared/public/jianzhongchen/ReflexBench/pi05/recovery-20261208-fk-v2/memguard-placement-v3`.
The tmux observer is `reflex-pi05-recovery-fk-v2-node4`; its log is
`recovery-20261208-fk-v2/controller-node4.log`.

Validation: the two original capability tests failed before implementation;
eleven tests pass on macOS and the Linux server. Independent review passed
before placement changes. The frozen evaluation, native protocol, contract,
watchdog and aggregation code were not edited. Final policy acceptance remains
the responsibility of strict aggregation and its independent runtime review.
