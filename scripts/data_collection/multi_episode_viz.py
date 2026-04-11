#!/usr/bin/env python
"""
多回合 LeRobot 数据集可视化脚本
支持在 Rerun 中一次性加载多个回合，可以通过 episode_index 时间轴切换查看
"""

import argparse
import gc
import logging
from pathlib import Path

import numpy as np
import rerun as rr
import torch
import torch.utils.data
import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def to_hwc_uint8_numpy(chw_float32_torch: torch.Tensor) -> np.ndarray:
    assert chw_float32_torch.dtype == torch.float32
    assert chw_float32_torch.ndim == 3
    c, h, w = chw_float32_torch.shape
    assert c < h and c < w, f"expect channel first images, but instead {chw_float32_torch.shape}"
    hwc_uint8_numpy = (chw_float32_torch * 255).type(torch.uint8).permute(1, 2, 0).numpy()
    return hwc_uint8_numpy


def visualize_episodes(
    repo_id: str,
    episodes: list[int],
    root: Path | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    tolerance_s: float = 1e-4,
    display_compressed_images: bool = True,
):
    """可视化多个回合"""
    
    print(f"\n{'='*60}")
    print(f"多回合可视化 - 共 {len(episodes)} 个回合")
    print(f"{'='*60}\n")
    
    # 初始化 Rerun
    rr.init(f"{repo_id}/multi_episodes", spawn=True)
    gc.collect()
    
    # 遍历每个回合
    for ep_idx in tqdm.tqdm(episodes, desc="加载回合"):
        print(f"\n正在加载 Episode {ep_idx}...")
        
        # 加载单个回合的数据集
        dataset = LeRobotDataset(repo_id, episodes=[ep_idx], root=root, tolerance_s=tolerance_s)
        
        dataloader = torch.utils.data.DataLoader(
            dataset,
            num_workers=num_workers,
            batch_size=batch_size,
        )
        
        # 遍历该回合的所有帧
        for batch in dataloader:
            for i in range(len(batch["index"])):
                # 设置时间轴：episode_index 用于切换回合，frame_index 用于帧内导航
                rr.set_time("episode", sequence=ep_idx)
                rr.set_time("frame", sequence=batch["frame_index"][i].item())
                rr.set_time("timestamp", timestamp=batch["timestamp"][i].item())
                
                # 记录相机图像
                for key in dataset.meta.camera_keys:
                    img = to_hwc_uint8_numpy(batch[key][i])
                    img_entity = rr.Image(img).compress() if display_compressed_images else rr.Image(img)
                    rr.log(key, entity=img_entity)
                
                # 记录动作
                if "action" in batch:
                    for dim_idx, val in enumerate(batch["action"][i]):
                        rr.log(f"action/{dim_idx}", rr.Scalars(val.item()))
                
                # 记录状态
                if "observation.state" in batch:
                    for dim_idx, val in enumerate(batch["observation.state"][i]):
                        rr.log(f"state/{dim_idx}", rr.Scalars(val.item()))
        
        # 释放内存
        del dataset, dataloader
        gc.collect()
    
    print(f"\n{'='*60}")
    print("✅ 所有回合已加载完成！")
    print("📌 使用方法:")
    print("   - 在 Rerun 窗口底部找到 'episode' 时间轴")
    print("   - 拖动 episode 滑块切换不同回合")
    print("   - 拖动 frame 滑块查看回合内的不同帧")
    print(f"{'='*60}\n")
    
    # 保持程序运行
    input("按 Enter 键退出...")


def parse_episode_range(episode_str: str, max_episodes: int) -> list[int]:
    """解析回合范围字符串
    
    支持格式:
    - "all": 所有回合
    - "0": 单个回合
    - "0,5,10": 多个指定回合
    - "0-10": 范围
    - "0-10,15,20-25": 混合
    """
    if episode_str.lower() == "all":
        return list(range(max_episodes))
    
    episodes = set()
    parts = episode_str.split(",")
    
    for part in parts:
        part = part.strip()
        if "-" in part:
            start, end = part.split("-")
            episodes.update(range(int(start), int(end) + 1))
        else:
            episodes.add(int(part))
    
    return sorted(list(episodes))


def main():
    parser = argparse.ArgumentParser(description="多回合 LeRobot 数据集可视化")
    
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="数据集路径",
    )
    parser.add_argument(
        "--episodes",
        type=str,
        default="0-9",
        help="要可视化的回合，支持: 'all', '0', '0,5,10', '0-10', '0-10,15,20-25'",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="数据集根目录（可选）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="DataLoader 批大小",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader 工作进程数",
    )
    parser.add_argument(
        "--tolerance-s",
        type=float,
        default=1e-4,
        help="时间戳容差",
    )
    parser.add_argument(
        "--display-compressed-images",
        type=int,
        default=1,
        help="是否显示压缩图像 (1=是, 0=否)",
    )
    
    args = parser.parse_args()
    
    # 先加载元数据获取总回合数
    print("正在读取数据集元数据...")
    temp_dataset = LeRobotDataset(args.repo_id, episodes=[0], root=args.root, tolerance_s=args.tolerance_s)
    max_episodes = temp_dataset.meta.total_episodes
    print(f"数据集共有 {max_episodes} 个回合")
    del temp_dataset
    gc.collect()
    
    # 解析回合范围
    episodes = parse_episode_range(args.episodes, max_episodes)
    print(f"将可视化以下回合: {episodes[:10]}{'...' if len(episodes) > 10 else ''} (共 {len(episodes)} 个)")
    
    # 开始可视化
    visualize_episodes(
        repo_id=args.repo_id,
        episodes=episodes,
        root=args.root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tolerance_s=args.tolerance_s,
        display_compressed_images=bool(args.display_compressed_images),
    )


if __name__ == "__main__":
    main()

