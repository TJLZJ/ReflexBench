# ACT baseline on 4090-40ka

Read `/shared/README.md` before using the server. Source and environments stay under
`~/Projects`; training and batch evaluation run through Slurm. Never modify shared
hardlinked package files or put temporary files in `/tmp`.

## Data and software

- Dataset: `cyx337/ReflexBench_dataset`, revision
  `9295b6e9878609a992047f0b8b65421a493299e7`.
- Data directory: `/shared/data/ReflexBench`, hardlinked from the default shared
  Hugging Face snapshot with `cp -rlL`. Source files remain read-only.
- Six tasks, 1,236 episodes, 40,869 frames. Conveyor has 236 episodes; each other
  task has 200. Both RGB cameras are 224x224, 25 FPS. State/action dimensions are 8.
- LeRobot v0.4.4: `../lerobot-reflexbench`, commit
  `8fff0fde7c79f23a93d845d1a50e985de01f8b8a`, editable in `.act-venv`.
- Python 3.11, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128.
- ResNet18 ImageNet backbone SHA256:
  `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.

The pinned dataset can be downloaded on dev after loading the user's configured
network proxy, without overriding HF cache paths:

```bash
source /etc/profile.d/clash.sh
cd ~/Projects/ReflexBench
export TMPDIR="$PWD/.tmp"
hf download cyx337/ReflexBench_dataset --repo-type dataset \
  --revision 9295b6e9878609a992047f0b8b65421a493299e7
snapshot=/shared/cache/huggingface/hub/datasets--cyx337--ReflexBench_dataset/snapshots/9295b6e9878609a992047f0b8b65421a493299e7
mkdir -p /shared/data/ReflexBench
cp -rlL "$snapshot"/. /shared/data/ReflexBench/
```

## Protocol

This is a short baseline for validating the training/evaluation pipeline, not a
claim to reproduce published model success rates. Train a separate ACT model per
task using all released demonstrations for that task. No offline held-out split
is claimed; evaluation uses fresh simulator resets with seed 1000. State/action
normalization uses the published dataset statistics; images use ImageNet statistics.

- Standard ACT: ResNet18, transformer dimension 512, encoder layers 4, decoder
  layer 1, VAE latent dimension 32, KL weight 10.
- Action chunk length 16; batch size 32; AdamW learning rate 1e-4 and backbone 1e-5.
- Seed 42; 3,000 updates; checkpoint every 1,000 updates.
- Evaluation: official `scripts/evaluation/eval.py`, task-specific official success
  checks, one environment, 20 episodes, absolute joint-position policy outputs,
  25 Hz control and inference, asynchronous mode, execute one action per update.
  Set `--async_chunk_steps 1` explicitly: the current upstream default can retain
  an exhausted one-action chunk and keep issuing freeze actions. A three-episode
  diagnostic exposed this (actions stopped after the initial update); that run
  is not a valid measure of learned policy performance.
- An HTTP policy server runs in the ACT environment while simulation runs in the
  separately validated Sim6 environment. The server is bound to localhost only.
- Camera observations travel through the upstream JPEG protocol. This is distinct
  from the evaluator's direct, uncompressed local backend.

The current upstream server observation binarizes finger position at 0.035 m;
the collector and local evaluator use 0.03 m. Thus states in the narrow
0.03–0.035 m band differ between collection and the official HTTP protocol.
This run retains the upstream server threshold and records the discrepancy.
`use_real_latency` is false: the asynchronous delay is a fixed simulated 40 ms,
and these results do not measure deployment performance with actual inference
latency included.

## Commands

The installed ACT dependency snapshot is `installed-act-requirements.txt`. To
recreate it on this server, clone the pinned LeRobot source before installing its
editable requirement. On another account, replace its absolute editable path in
a project-local copy of the requirements file.

```bash
cd ~/Projects/ReflexBench
mkdir -p .tmp
export TMPDIR="$PWD/.tmp"
git clone https://github.com/huggingface/lerobot.git ../lerobot-reflexbench
git -C ../lerobot-reflexbench checkout 8fff0fde7c79f23a93d845d1a50e985de01f8b8a
uv venv -p 3.11 .act-venv
uv pip install --python .act-venv/bin/python \
  'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128' \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .act-venv/bin/python -r installed-act-requirements.txt
uv pip check --python .act-venv/bin/python
```

Download the standard torchvision ResNet18 weight file before submitting offline
jobs, and verify the hash listed above. Its expected cache path is
`~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`; the original URL is
`https://download.pytorch.org/models/resnet18-f37072fd.pth`.

```bash
cd ~/Projects/ReflexBench
sbatch scripts/act/train.sbatch ball_catching 3000 baseline-v1
# Only after a completed checkpoint and Sim6 camera validation:
sbatch scripts/act/eval.sbatch ball_catching baseline-v1 20
# After the first task's end-to-end check, train the remaining five (%2 concurrency):
sbatch scripts/act/train_remaining.sbatch
# After that array completes, evaluate the remaining five (%1 concurrency):
sbatch scripts/act/eval_remaining.sbatch
.act-venv/bin/python scripts/act/summarize_results.py \
  --root /shared/public/"$(id -un)"/ReflexBench/act/baseline-v1 \
  --output /shared/public/"$(id -un)"/ReflexBench/act/results.json --require-all
```

Task names: `ball_catching`, `conveyor_belt_pick_and_place`, `whack_a_mole`,
`rolling_ball_interception`, `ball_throwing`, `rotating_peg_insertion`.

Output root: `/shared/public/jianzhongchen/ReflexBench/act`.
Data audit: `data-validation.json` (source index consistency and 18 dual-camera
decoded samples), `dataset-manifest.json` (file sizes, hashes, hardlink counts).
Training/evaluation logs: `logs/`. Per-task weights/configs/results:
`baseline-v1/<task>/`. No models are uploaded to Hugging Face.

Simulation version compatibility and final measured results must be checked
separately; environment startup alone is not a successful learned policy evaluation.

## First completed end-to-end validation (2026-12-01)

Ball catching training job `147295` completed 3,000 updates in 15m50s with exit
code 0. The checkpoint is `baseline-v1/ball_catching/checkpoints/003000/pretrained_model`.
The final logged training loss is 0.055 (training loss, not held-out accuracy).

A bounded dev-only Isaac Sim 5.1 check of that checkpoint completed 20 fresh
episodes: **2/20 successes (10%)**, 639 HTTP predictions, zero policy-server
errors. The rollout portion took 68.07 seconds. Both policy and simulator were
audited on the same idle GPU 0. All 20 fixed-camera videos were saved. The short
test process exited 0 and its server was stopped automatically.

Evidence under `baseline-v1/ball_catching/`: `dev-final-3000-20ep.json`,
`dev-server-stats-3000.json`, `dev-final-exit-code.txt`, `dev-eval-3000.log`,
`dev-final-videos/`. This is a 5.1 development validation, distinct from the
subsequent Sim6 Slurm evaluation. The five-task training array is `149949`.

## Completed six-task Sim6 evaluation (2026-12-01)

All six models completed 3,000 updates. Each final checkpoint was loaded into a
new policy server and evaluated for 20 fresh episodes using the protocol above.
Training jobs `147295` and `149949_0`–`149949_4`, and evaluation jobs `150012` and
`150057_0`–`150057_4`, all finished `COMPLETED` with exit code `0:0`.

| Task | Training episodes | Successes / evaluation episodes | Success rate | Evaluation job ID |
| --- | ---: | ---: | ---: | ---: |
| Ball catching | 200 | 1 / 20 | 5% | 150012 |
| Conveyor belt pick and place | 236 | 7 / 20 | 35% | 150058 |
| Whack a mole | 200 | 20 / 20 | 100% | 150070 |
| Rolling ball interception | 200 | 20 / 20 | 100% | 150077 |
| Ball throwing | 200 | 1 / 20 | 5% | 150079 |
| Rotating peg insertion | 200 | 2 / 20 | 10% | 150057 |

Array child job IDs can differ from the array index notation. Exact evidence is
in `baseline-v1/<task>/evaluations/sim6-<job ID>/`: `eval-20.json`,
`policy-stats.json`, `checkpoint-sha256.txt`, policy logs, and 20 fixed-camera
videos per task. Every completed evaluation had nonzero policy predictions and
zero policy-server errors. `results.json` records all six result and checkpoint
paths and has `all_six_complete: true`.

This validates all six training-to-simulation paths. It does not establish
convergence, multi-seed robustness, or comparability with published success rates.
In particular, the Sim6 compatibility runtime and fixed simulated latency must
remain part of any report of these numbers. Do not combine them with the earlier
Sim5.1 development result.
