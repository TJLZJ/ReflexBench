#!/usr/bin/env python3
"""
ACT (Action Chunking Transformers) 训练脚本 - 使用 EMBench pick-place 数据集

数据集信息:
- 数据路径: 转换后的 LeRobot 格式数据集
- 特征:
  - observation.images.fixed_cam: (3, 224, 224) - 固定摄像头 RGB 图像
  - observation.images.wrist_cam: (3, 224, 224) - 手腕摄像头 RGB 图像
  - observation.state: (8,) - 7 个关节角度 + 1 个夹爪状态
  - action: (8,) - 7 个关节绝对目标位置 + 1 个夹爪意图 (0=闭合, 1=张开)

ACT 核心特点:
- 一次输出多步动作 (Action Chunk)，默认 chunk_size=100
- 使用 VAE 进行训练，提升泛化能力
- ResNet18 作为视觉骨干网络
- 推理时使用动作队列，大幅提升控制频率

训练配置:
- 使用 lerobot-train 命令行工具
- 支持断点续训 (--resume)
- 使用 TensorBoard 监控

参考文献:
- Paper: https://tonyzhaozh.github.io/aloha
- Code: https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies/act
"""

import subprocess
import sys
import os
import argparse
from pathlib import Path


def _task_slug_from_name(name: str) -> str:
    normalized = name.lower()
    for suffix in ("-datacollection-v0", "-play-v0", "-ik-abs-v0", "-ik-rel-v0", "-v0"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
            break
    for suffix in (".hdf5",):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
            break
    tokens = [
        token for token in normalized.replace("-", "_").split("_")
        if token and token not in {"franka", "panda", "ur5", "ur10", "xarm", "kinova", "datacollection"}
    ]
    if not tokens:
        return normalized.replace("-", "_")
    return "_".join(tokens)


def _infer_task_slug_from_input(input_path: str) -> str:
    path = Path(input_path)
    name = path.name
    if path.parent.name and path.parent.name not in {"lerobot_dataset", "."}:
        return _task_slug_from_name(path.parent.name)
    return _task_slug_from_name(name)


def _resolve_output_dir(input_path: str, requested_output: str) -> str:
    output_path = Path(requested_output)
    if requested_output.startswith(".") or output_path.is_absolute() or output_path.parent != Path("."):
        return str(output_path)
    base_dir = Path(__file__).resolve().parent / "outputs"
    return str(base_dir / _infer_task_slug_from_input(input_path) / output_path.name)

# ===== 命令行参数 =====
parser = argparse.ArgumentParser(description="ACT 训练脚本")
parser.add_argument("--input", type=str, required=True, help="LeRobot 格式数据集路径")
parser.add_argument("--output", type=str, required=True, help="输出目录")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--steps", type=int, default=50000)
parser.add_argument("--chunk_size", type=int, default=8)
parser.add_argument("--log_freq", type=int, default=100)
parser.add_argument("--save_freq", type=int, default=5000)
parser.add_argument(
    "--lerobot_dir", type=str, default=None,
    help="Path to the lerobot source repo (containing pyproject.toml). "
         "Required only if lerobot is installed from source and lerobot-train "
         "must be run from that directory.",
)
args = parser.parse_args()

DATASET_PATH = args.input
OUTPUT_DIR = _resolve_output_dir(DATASET_PATH, args.output)

# ===== 训练参数 =====
BATCH_SIZE = args.batch_size
TOTAL_STEPS = args.steps

# 日志和保存频率
LOG_FREQ = args.log_freq
SAVE_FREQ = args.save_freq

# 自动检测断点续训
# 优先使用 checkpoints/last；如果没有，再回退到最大的数字步数目录
def find_resume_config(output_dir: str) -> str | None:
    checkpoint_dir = Path(output_dir) / "checkpoints"
    if not checkpoint_dir.exists():
        return None

    last_config = checkpoint_dir / "last" / "pretrained_model" / "train_config.json"
    if last_config.exists():
        return str(last_config)

    candidates: list[tuple[int, str]] = []
    for child in checkpoint_dir.iterdir():
        if not child.is_dir() or child.name == "last":
            continue
        config_path = child / "pretrained_model" / "train_config.json"
        if not config_path.exists():
            continue
        step = int(child.name) if child.name.isdigit() else -1
        candidates.append((step, str(config_path)))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


resume_flag = "false"
config_path = find_resume_config(OUTPUT_DIR) or ""
if config_path:
    resume_flag = "true"
    print(f"[INFO] 检测到已有 checkpoint，开启断点续训 (resume=true)")
    print(f"[INFO] 使用配置文件: {config_path}")

# ===== ACT 特有参数 =====
CHUNK_SIZE = args.chunk_size

print("=" * 60)
print("ACT (Action Chunking Transformers) 训练配置")
print("=" * 60)
print(f"数据集路径: {DATASET_PATH}")
print(f"输出目录: {OUTPUT_DIR}")
print(f"Batch Size: {BATCH_SIZE}")
print(f"总训练步数: {TOTAL_STEPS}")
print(f"Chunk Size: {CHUNK_SIZE}")
print(f"日志频率: 每 {LOG_FREQ} 步")
print(f"保存频率: 每 {SAVE_FREQ} 步")
print("=" * 60)

# ===== 构建训练命令 =====
# 数据集中的相机键名已经是 observation.images.fixed_cam 和 observation.images.wrist_cam
# 与 ACT 模型期望的格式一致，不需要重命名

cmd = [
    "lerobot-train",
    # 使用 ACT 策略 (从头训练，不需要预训练权重)
    "--policy.type=act",
    
    # 数据集配置
    f"--dataset.repo_id=local/{Path(DATASET_PATH).name}",  # 本地数据集标识
    f"--dataset.root={DATASET_PATH}",
    
    # 训练参数
    f"--batch_size={BATCH_SIZE}",
    f"--steps={TOTAL_STEPS}",
    f"--output_dir={OUTPUT_DIR}",
    f"--resume={resume_flag}",         # 自动续训
]

# 如果是续训，必须添加 config_path
if resume_flag == "true":
    cmd.append(f"--config_path={config_path}")

cmd.extend([
    "--job_name=act_lift_cube",
    "--policy.device=cuda",
    
    # ACT 特有参数
    f"--policy.chunk_size={CHUNK_SIZE}",
    f"--policy.n_action_steps={CHUNK_SIZE}",  # 必须 <= chunk_size
    "--policy.use_vae=true",           # 使用 VAE 训练
    "--policy.vision_backbone=resnet18",  # 视觉骨干网络
    
    # 日志和保存
    f"--log_freq={LOG_FREQ}",
    f"--save_freq={SAVE_FREQ}",
    "--wandb.enable=false",  # 不使用 wandb，使用 TensorBoard
    
    # 其他配置
    "--num_workers=8",         # 减少 worker 数量以降低内存压力
    "--eval_freq=0",           # 不进行评估（没有仿真环境）
    "--policy.push_to_hub=false",  # 不推送到 HuggingFace Hub
])

print("\n执行命令:")
print(" \\\n  ".join(cmd))
print()

# 切换到 lerobot 目录（如果指定）
if args.lerobot_dir:
    os.chdir(args.lerobot_dir)

# 执行训练
result = subprocess.run(cmd, env={**os.environ})

sys.exit(result.returncode)
