# Native rotating-peg reset validation

This is a simulator regression validation, not a policy success-rate result.

| Run | Source | Environments | Outcome |
| --- | --- | ---: | --- |
| 200235 | Original | 1 | Expected assertion failure, exit 1; history pairing and peg placement fail, validity checks pass |
| 200240 | Corrected | 1 | All checks pass, exit 0 |
| 200264 | Corrected | 2 | All checks pass, including environment 1 subset isolation and automatic reset, exit 0 |

All three runs use the same probe SHA:
`cc16d0f609c27f8622f04f16927437fc1af2c3ceac4cbfa50fda19676b17cb3e`.

Original protocol:
`33864740cc65faade66e8b1fe4dce25fd28c30b059b1c44b46e241ea2c235cb7`.
Corrected protocol:
`36ff69529e7e86a161bb7150d762199ba87e8e0e63da15b64c9c01864ff7cd09`.
Only the native rotating-peg events file changes within the protocol fingerprint.

The original source produces different peg positions after two different prior
joint configurations and the same reset seed. All non-peg state fields are
identical. With the fix, full state hashes match, the peg is exactly 0.045 m below
the current end effector, and simulation time, physical steps and RNG states are
unchanged inside the reset event. Bare and instrumented runs agree exactly.
Baseline/candidate first-reset non-peg fields also agree exactly; the corrected
peg position is an intentional protocol change.

`native-validation.json` binds full remote evidence and source/protocol hashes.
The report copies here match its remote report hashes. Full evidence is retained
on 4090-40ka under:
`/shared/public/jianzhongchen/ReflexBench/pi05/rotation-reset-validation-20261208`.

Earlier diagnostic attempts remain preserved: 199990 had a wrapper-signature
startup error; 200066 and 200218 recorded behavioral failures but exited with
SIGSEGV after testing. Markers in 200218 showed both explicit close calls returned
before that abnormal exit. The final probe uses explicit closes followed by a
flushed process exit, as documented in `diagnostics/ROTATION_RESET.md`; it does not
claim to repair Kit interpreter finalization.

The old rotation batch 198938 is quarantined for unpaired initial conditions;
its completed/failed/canceled outputs are not accepted as corrected-protocol
scores. Previously accepted 10-model/14,400-episode results retain the original
protocol. Formal recovery must rerun both rotation models under the corrected
protocol and retain per-row protocol identity. The native rollout stall cause
remains separate and unproven.
