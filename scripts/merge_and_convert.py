#!/usr/bin/env python3
"""
合并多个 wbcd_* 目录的数据，并转换为 LeRobot 格式
- 正式数据 300 条 → wbcd_main（按 TRAIN_RATIO 划分 train/val）
- Debug 数据 6 条 → wbcd_debug
"""

import os
import shutil
import random
import argparse

# ============ 可配置参数 ============
TRAIN_RATIO = 0.9       # 训练集比例，可修改
SHUFFLE = True          # 是否随机打乱后再划分
RANDOM_SEED = 42        # 随机种子，保证可复现
# ===================================

BASE_DIR = "/data/vepfs/users/intern/lingyue.yang/RoboTwin/data/packing"

# 18 个源目录，按顺序排列
SOURCE_DIRS = [
    "wbcd_0_0", "wbcd_0_1", "wbcd_0_2",
    "wbcd_1_0", "wbcd_1_1", "wbcd_1_2",
    "wbcd_2_0", "wbcd_2_1", "wbcd_2_2",
    "wbcd_3_0", "wbcd_3_1", "wbcd_3_2",
    "wbcd_4_0", "wbcd_4_1", "wbcd_4_2",
    "wbcd_5_0", "wbcd_5_1", "wbcd_5_2",
]

EPISODES_PER_DIR = 17  # 每个目录的 episode 数量


def collect_all_episodes():
    """收集所有 episode 的路径信息"""
    episodes = []
    for src_dir in SOURCE_DIRS:
        src_path = os.path.join(BASE_DIR, src_dir)
        for ep_id in range(EPISODES_PER_DIR):
            episode_info = {
                "src_dir": src_dir,
                "src_path": src_path,
                "ep_id": ep_id,
                "hdf5": os.path.join(src_path, "data", f"episode{ep_id}.hdf5"),
                "instruction": os.path.join(src_path, "instructions", f"episode{ep_id}.json"),
                "video": os.path.join(src_path, "video", f"episode{ep_id}.mp4"),
            }
            # 检查文件是否存在
            if os.path.exists(episode_info["hdf5"]):
                episodes.append(episode_info)
            else:
                print(f"警告: 缺少文件 {episode_info['hdf5']}")
    return episodes


def create_target_dirs(target_name):
    """创建目标目录结构"""
    target_path = os.path.join(BASE_DIR, target_name)
    for subdir in ["data", "instructions", "video"]:
        os.makedirs(os.path.join(target_path, subdir), exist_ok=True)
    return target_path


def copy_episodes(episodes, target_path, start_id=0):
    """复制 episodes 到目标目录，重新编号"""
    for i, ep in enumerate(episodes):
        new_id = start_id + i
        # 复制 hdf5
        if os.path.exists(ep["hdf5"]):
            shutil.copy2(ep["hdf5"], os.path.join(target_path, "data", f"episode{new_id}.hdf5"))
        # 复制 instruction
        if os.path.exists(ep["instruction"]):
            shutil.copy2(ep["instruction"], os.path.join(target_path, "instructions", f"episode{new_id}.json"))
        # 复制 video
        if os.path.exists(ep["video"]):
            shutil.copy2(ep["video"], os.path.join(target_path, "video", f"episode{new_id}.mp4"))
        
        if (i + 1) % 50 == 0:
            print(f"  已复制 {i + 1}/{len(episodes)} 个 episode")
    
    print(f"  完成: 共复制 {len(episodes)} 个 episode 到 {target_path}")


def main():
    parser = argparse.ArgumentParser(description="合并并划分数据集")
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO, 
                        help=f"训练集比例 (默认: {TRAIN_RATIO})")
    parser.add_argument("--no-shuffle", action="store_true", 
                        help="不随机打乱数据")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help=f"随机种子 (默认: {RANDOM_SEED})")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅显示计划，不实际复制")
    args = parser.parse_args()
    
    train_ratio = args.train_ratio
    shuffle = not args.no_shuffle
    random.seed(args.seed)
    
    print("=" * 50)
    print("合并数据集配置:")
    print(f"  训练集比例: {train_ratio}")
    print(f"  随机打乱: {shuffle}")
    print(f"  随机种子: {args.seed}")
    print("=" * 50)
    
    # 1. 收集所有 episodes
    print("\n[1/4] 收集所有 episode...")
    all_episodes = collect_all_episodes()
    print(f"  共找到 {len(all_episodes)} 个 episode")
    
    if len(all_episodes) != 306:
        print(f"  警告: 预期 306 个 episode，实际 {len(all_episodes)} 个")
    
    # 2. 划分数据
    print("\n[2/4] 划分数据...")
    # 前 300 条为正式数据，后 6 条为 debug 数据
    main_episodes = all_episodes[:300]
    debug_episodes = all_episodes[300:306]
    
    print(f"  正式数据: {len(main_episodes)} 条")
    print(f"  Debug 数据: {len(debug_episodes)} 条")
    
    # 打乱正式数据
    if shuffle:
        random.shuffle(main_episodes)
        print("  已随机打乱正式数据")
    
    # 按比例划分 train/val
    train_num = int(len(main_episodes) * train_ratio)
    train_episodes = main_episodes[:train_num]
    val_episodes = main_episodes[train_num:]
    
    print(f"  训练集: {len(train_episodes)} 条")
    print(f"  验证集: {len(val_episodes)} 条")
    
    if args.dry_run:
        print("\n[Dry Run] 仅显示计划，不实际复制")
        return
    
    # 3. 创建目录并复制
    print("\n[3/4] 创建目录并复制文件...")
    
    # 创建 wbcd_main 目录（包含 train 和 val 子目录）
    main_train_path = create_target_dirs("wbcd_main/train")
    main_val_path = create_target_dirs("wbcd_main/val")
    debug_path = create_target_dirs("wbcd_debug")
    
    print(f"\n复制训练集 ({len(train_episodes)} 条) 到 wbcd_main/train/...")
    copy_episodes(train_episodes, main_train_path)
    
    print(f"\n复制验证集 ({len(val_episodes)} 条) 到 wbcd_main/val/...")
    copy_episodes(val_episodes, main_val_path)
    
    print(f"\n复制 Debug 数据 ({len(debug_episodes)} 条) 到 wbcd_debug/...")
    copy_episodes(debug_episodes, debug_path)
    
    # 4. 完成
    print("\n[4/4] 完成!")
    print("=" * 50)
    print("输出目录:")
    print(f"  训练集: {main_train_path} ({len(train_episodes)} 条)")
    print(f"  验证集: {main_val_path} ({len(val_episodes)} 条)")
    print(f"  Debug:  {debug_path} ({len(debug_episodes)} 条)")
    print("=" * 50)


if __name__ == "__main__":
    main()
