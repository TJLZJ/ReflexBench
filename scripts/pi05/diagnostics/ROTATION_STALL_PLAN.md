# Isolated native stall investigation plan (not launched)

The formal recovery and diagnostics are separate. A diagnostic never supplies a
replacement score or changes the frozen evaluation protocol.

Evidence under the v2 recovery root:

| Failed allocation | Last completed episode count | Last recorded boundary | GPU |
| --- | ---: | --- | --- |
| 202583_481 | 26 | Seed20026, action38; predict45 at observation0 already returned | node2 / GPU-b0ea6d84-5129-7e49-cdc2-dd4404aba876 |
| 204843_454 | 33 | Seed20033, action7 (old); predict703 at observation6 already returned | node2 / GPU-9a17672c-2930-2114-4922-a8be782571ad |

Both watchdogs observed approximately 600 seconds without trace progress. GPU
memory stayed constant near13GiB and utilization near7%; the simulator thread
was runnable, the policy process polling, and no CUDA/DeviceLost exception was
logged. A native stack was unavailable. An action trace is written after the
physics step and frame capture, but before `_process_dones`. The next unobserved
operation could therefore be done processing (including a short-circuit reset),
next action conversion, physics, or rendering. These observations do not locate
a particular native function or establish a hardware cause.

## Proposed sequence, after separate review and GPU scheduling authorization

1. A new Slurm diagnostic uses the same simulator, checkpoint, seed20033 and
   control configuration. It first requires an exact initial-state hash match.
   Its outputs go to a diagnostic directory, never a formal cell directory.
2. Replay the seven recorded `env_action`/absolute targets while preserving the
   original camera and done-processing paths. Add diagnostic-only before/after
   markers around conversion, phase tracking, `env.step`, frame capture and
   `_process_dones`; register timed `faulthandler` dumps. Do not add physical
   warmup steps or GPU synchronizations that might conceal the timing defect.
3. The original unexecuted action8 is unknown: request traces contain gripper
   values, not every joint in the returned chunk. Regenerate requests at
   observation steps0/3/6 using the frozen policy; noise is keyed by episode and
   observation step. Compare regenerated known actions against the recorded
   prefix before proceeding, and retain full chunks plus existing input PNGs in
   the new diagnostic. Original PNGs were not retained, so this is reconstructed
   continuation, not a proven byte-for-byte replay of the missing action.
4. If a single seeded episode does not reproduce the stall, replay the recorded
   prior33 episodes and camera request cadence before the target episode. This
   probes hidden simulator/render history beyond the stored physical state.
   Non-reproduction must be reported as such, not as a fix.
5. Compare a control allocation on node3/5 with a separately authorized node2
   allocation, recording the actual Slurm-assigned UUID. Never select an
   unallocated GPU. UUID correlation alone is not causal proof.

Startup and progress bounds remain explicit. More logging and shorter diagnostic
stack-dump intervals are useful; merely extending the formal600-second timeout
is not a remedy. If evidence motivates a native semantic change, it requires a
new protocol identity and the same strict pairing rules as the reset correction.
