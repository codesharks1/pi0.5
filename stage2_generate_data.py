"""Stage 2 连续轨迹 + 子任务联合数据生成器（搬砖层：已完整实现）。

每条训练样本严格对齐 π0.5 公式 (1)：
- image:            (3, 64, 64) 当前观测图像
- input_ids:        (24,) 文本序列 = [hl clean table state <locY> <locX> open/closed <sep> subtask ... <eos> <pad>...]
                    - Prefix = "hl clean table state <locY> <locX> open/closed <sep>"
                    - Suffix = "subtask pick apple <eos>" / "subtask place apple in bowl <eos>" / "subtask done <eos>"
                    - 左侧 Cross-Entropy 监督：学会从画面+大指令拆出当前子任务
- text_prefix_lens: 文本 Prefix 长度 P（含 <sep>）
- actions:          (H=8, 3) 未来 8 步连续动作块 [dy_norm, dx_norm, grip_cmd]
                    - 右侧 Flow Matching MSE 监督：在左侧（图像+子任务）条件下，去噪生成平滑连续动作块！

运行方式：
    & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\stage2_generate_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from stage2_env import ACTION_DIM, CHUNK_SIZE, ContinuousDesktopEnv
from tokenizer import MiniTokenizer


def collect_stage2_split(
    num_episodes: int,
    seed: int,
    tokenizer: MiniTokenizer,
    max_text_len: int = 24,
) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)

    images_list: List[np.ndarray] = []
    input_ids_list: List[List[int]] = []
    text_prefix_lens: List[int] = []
    action_chunks_list: List[np.ndarray] = []

    for _ in range(num_episodes):
        env = ContinuousDesktopEnv(seed=int(rng.integers(0, 10_000_000)))

        # 先跑完整条专家轨迹，收集每一步的观测、子任务和连续动作
        ep_imgs: List[np.ndarray] = []
        ep_prefixes: List[str] = []
        ep_suffixes: List[str] = []
        ep_actions: List[np.ndarray] = []

        for _step in range(36):
            img = env.render_chw_float()
            subtask = env.get_high_level_subtask()
            state_txt = env.get_state_text()
            act = env.expert_single_action()

            ep_imgs.append(img)
            ep_prefixes.append(f"hl clean table {state_txt}")
            ep_suffixes.append(subtask)
            ep_actions.append(act)

            _, done = env.step(act)
            if done:
                # 补 2 帧完成停机态
                done_img = env.render_chw_float()
                done_state = env.get_state_text()
                done_act = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                for _k in range(2):
                    ep_imgs.append(done_img)
                    ep_prefixes.append(f"hl clean table {done_state}")
                    ep_suffixes.append("subtask done")
                    ep_actions.append(done_act)
                break

        # 滑动窗口切片出长度 H=8 的未来连续动作块（末尾不足 8 步用最后停机动作补齐）
        T_ep = len(ep_actions)
        for t in range(T_ep):
            chunk = np.zeros((CHUNK_SIZE, ACTION_DIM), dtype=np.float32)
            for h in range(CHUNK_SIZE):
                idx = min(t + h, T_ep - 1)
                chunk[h] = ep_actions[idx]

            ids, p_len = tokenizer.encode_pair(
                ep_prefixes[t], ep_suffixes[t], max_text_len=max_text_len
            )
            images_list.append(ep_imgs[t])
            input_ids_list.append(ids)
            text_prefix_lens.append(p_len)
            action_chunks_list.append(chunk)

    return {
        "images": torch.from_numpy(np.stack(images_list, axis=0)),  # (N, 3, 64, 64)
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),  # (N, 24)
        "text_prefix_lens": torch.tensor(text_prefix_lens, dtype=torch.long),  # (N,)
        "actions": torch.from_numpy(np.stack(action_chunks_list, axis=0)),  # (N, 8, 3)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 π0/π0.5 Stage 2 连续动作块 + 子任务联合数据")
    parser.add_argument("--train-episodes", type=int, default=260)
    parser.add_argument("--val-episodes", type=int, default=40)
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MiniTokenizer()

    train_d = collect_stage2_split(args.train_episodes, seed=101, tokenizer=tok)
    val_d = collect_stage2_split(args.val_episodes, seed=2027, tokenizer=tok)

    torch.save(train_d, out_dir / "stage2_train.pt")
    torch.save(val_d, out_dir / "stage2_val.pt")
    print(
        f"[OK] Stage 2 训练集: {len(train_d['actions'])} 条 | "
        f"actions shape={tuple(train_d['actions'].shape)}"
    )
    print(f"[OK] Stage 2 验证集: {len(val_d['actions'])} 条")
    print(f"[OK] 已保存到: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
