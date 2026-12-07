# Rotation reset regression

The rotating peg reset placed the peg using end-effector transforms from the
previous episode. Reset events write the new robot joint positions before the
environment's normal forward pass. Reading `FrameTransformer.data` inside the
peg reset therefore read old PhysX link poses and marked that sensor cache clean.
The later forward pass updated the robot but did not move the already placed peg.

The fix performs a forward kinematics update and invalidates the selected frame
sensor before reading the gripper position. It does not advance physics, draw
random numbers, or change policy timing. The source is covered by the evaluation
protocol fingerprint, so results under the old and new protocols must remain
separately identified.

## Reproduction and evidence

`test_rotation_reset.py` exercises the actual function through a CPU seam. The
original source fails the history-independence and nonzero-subset tests; the
fixed source passes all three tests. This seam alone is not native PhysX proof.

`rotation_reset_probe.py` runs real Isaac Sim environments under Slurm. Two
different prior joint poses are followed by the same reset seed. It checks full
physical initial-state hashes, fresh end-effector placement, real timeout-driven
automatic resets, and (with two environments) resetting only environment 1.
Each experiment runs first without event instrumentation and then with it,
requiring identical initial states. The instrumented reset records simulation
time, step counters and Python/NumPy/Torch/CUDA RNG states before and after.

`validate_rotation_reset.py` binds the red/green reports to the exact source and
protocol hashes, validates mandatory checks and process exits, compares the
first reset's non-peg fields, and writes `native-validation.json` once. The
independent review is separate and binds that manifest's SHA-256.

Evidence root on 4090-40ka:
`/shared/public/jianzhongchen/ReflexBench/pi05/rotation-reset-validation-20261208`.
These are diagnostic trajectories, not policy evaluation scores.

## Diagnostic shutdown boundary

Initial diagnostics completed all assertions but exited with SIGSEGV. A repeat
with progress markers confirmed that both explicit `env.close` and `app.close`
calls returned before the abnormal exit. Those errors are retained. The final diagnostic calls both closes,
records their return status, flushes output, and uses `os._exit` to bypass that
later finalization. Close exceptions remain errors. The policy evaluator's exit
behavior is unchanged; the underlying finalization defect is not claimed fixed.

Earlier native rollout stalls remain a separate issue. This reset fix proves
initial-state determinism; it does not establish what caused those stalls.
