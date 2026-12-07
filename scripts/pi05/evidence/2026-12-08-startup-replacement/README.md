# Cell 454 explicit budget supplement (not final results)

The active supplement is `startup-replacement-v2`. Its profile and independent
review are copied here byte-for-byte. The superseded v1 profile/review are retained
as review history; v1 never submitted a GPU job. The v2 delta explicitly binds
the supplement-file and review-file SHA-256 in every actual submission receipt.

Only cell 454 receives one replacement: three total submissions, at most two
effective evaluation attempts. The frozen original contract still permits two;
this is an openly recorded exception. The two original failures remain intact.
Every other cell remains limited to two submissions, and a fourth for 454 is
rejected. The selected output must still contain all 50 original episodes.

`profile.json` contains `zero_start_proof`: the 202583_454 policy server never
passed its persistent readiness/info gates, and the frozen launcher cannot start
the simulator before those gates. The original directory has only an empty
server log and two resource samples. Slurm explicitly records the node4 memory
guard kill, FAILED 0:9. This proof goes beyond absent results.

The two native-stall evidence files are separate observations. 202583_481 stopped
after 26 completed episodes and later succeeded on its ordinary retry.
204843_454 stopped after 33 completed episodes, seed 20033 action 7. Finite logged
actions, resource samples and watchdog records do not establish the exact native
function or a hardware cause. The diagnostic replay document is an unexecuted
plan, not a validated explanation.

After independent review, tmux `reflex-pi05-recovery-fk-v2-startup454` launched
job 206477_454. The launch and sbatch intent/receipt copies bind the actual code,
supplement and review hashes. Its actual placement excludes node2 and node4 as a
precaution, retaining concurrency 4 and no requeue. Later whack models retain
only the existing node4 exclusion and their original budget.

All 35 previously successful H50 cells and all failed partial outputs remain
preserved. At launch, strict acceptance was still 11 models / 15,750 episodes;
the replacement and later whack models were not yet accepted. Final acceptance
must bind the supplement, independent review, final budget audit and selected
third attempt. This archive alone is not that acceptance.

Validation: 11 CPU tests passed on macOS and Linux, including real SIGTERM during
evidence validation and after durable intent creation, receipt replay without a
second submit, and explicit rejection of a fourth attempt. The independent v2
review passed before launch. Frozen evaluation/native/aggregation code and the
original contract were not modified.

Remote root:
`/shared/public/jianzhongchen/ReflexBench/pi05/recovery-20261208-fk-v2`.
Current supplement: `startup-replacement-v2`; log: `controller-startup454.log`.
