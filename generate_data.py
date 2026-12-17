"""4 合一多任务合成数据生成器（搬砖层：已完整实现）。

每个训练样本统一为 (image, prefix, suffix, task_type)：
1. WD (qa):     基础视觉问答（苹果/干扰物颜色、碗在左/右、是否抓着苹果）
2. BBox:        目标检测（PaliGemma 原生 <loc> 四坐标格式）
3. HL (pi0.5):  高层语义拆解 ("hl clean table" -> "subtask pick apple" / "place apple in bowl" / "done")
4. LL (pi0.5):  底层离散动作 + State ("ll subtask ... state <locY> <locX> open" -> "<act_right>")

输出：
- data/train_samples.jsonl / data/val_samples.jsonl（人类可读，方便核对和做视频素材）
- data/train_tensors.pt / data/val_tensors.pt（预打包张量，1-2 分钟极速训练）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from env import DesktopEnv
from tokenizer import MiniTokenizer


def make_qa_sample(env: DesktopEnv, rng: np.random.Generator) -> tuple[str, str]:
    s = env.state
    choice = int(rng.integers(0, 4))
    if choice == 0:
        return "qa what color is the distractor", s.distractor_color
    if choice == 1:
        return "qa is gripper holding apple", ("yes" if s.holding_apple else "no")
    if choice == 2:
        side = "left" if s.bowl_x < 8 else "right"
        return "qa where is the bowl", side
    side = "left" if s.apple_x < 8 else "right"
    return "qa where is the apple", side


def make_bbox_sample(env: DesktopEnv, rng: np.random.Generator) -> tuple[str, str]:
    target = ["apple", "bowl", "distractor"][int(rng.integers(0, 3))]
    return f"detect {target}", env.get_bbox_tokens(target)


def collect_split(
    num_episodes: int,
    seed: int,
    tokenizer: MiniTokenizer,
    max_text_len: int = 24,
) -> tuple[List[Dict], Dict[str, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    jsonl_records: List[Dict] = []

    images_list: List[np.ndarray] = []
    input_ids_list: List[List[int]] = []
    text_prefix_lens: List[int] = []
    task_ids: List[int] = []  # 0=WD, 1=BBox, 2=HL, 3=LL

    for ep in range(num_episodes):
        env = DesktopEnv(seed=int(rng.integers(0, 10_000_000)))
        for step_idx in range(36):
            img = env.render_chw_float()
            subtask = env.get_high_level_subtask()
            action = env.get_expert_action()
            state_txt = env.get_state_text()

            # 1) LL 样本：每一步都采样（核心闭环动作密度最高）
            ll_prefix = f"ll {subtask} {state_txt}"
            ll_suffix = action
            samples = [("LL", 3, ll_prefix, ll_suffix)]

            # 2) HL 样本：每 2 步采样一次（或在关键状态切换点必采）
            if step_idx % 2 == 0 or action in ("<act_close>", "<act_open>", "<act_done>"):
                samples.append(("HL", 2, "hl clean table", subtask))

            # 3) WD 与 BBox 样本：每 3 步各采样一次，防止纯控制过拟合
            if step_idx % 3 == 0:
                qa_p, qa_s = make_qa_sample(env, rng)
                bb_p, bb_s = make_bbox_sample(env, rng)
                samples.append(("WD", 0, qa_p, qa_s))
                samples.append(("BBox", 1, bb_p, bb_s))

            for task_name, task_id, prefix, suffix in samples:
                ids, p_len = tokenizer.encode_pair(prefix, suffix, max_text_len=max_text_len)
                images_list.append(img)
                input_ids_list.append(ids)
                text_prefix_lens.append(p_len)
                task_ids.append(task_id)

                # JSONL 仅保存前 400 条全量可读样例 + 全部元信息，避免 JSONL 体积过大
                if len(jsonl_records) < 400:
                    jsonl_records.append(
                        {
                            "episode": ep,
                            "step": step_idx,
                            "task": task_name,
                            "prefix": prefix,
                            "suffix": suffix,
                            "state": env.snapshot_dict(),
                        }
                    )

            _, done = env.step(action)
            if done:
                # 额外补 1 条完成态的 HL + LL (<act_done>)，让模型学会优雅停机
                done_img = env.render_chw_float()
                for task_name, task_id, prefix, suffix in (
                    ("HL", 2, "hl clean table", "subtask done"),
                    ("LL", 3, f"ll subtask done {env.get_state_text()}", "<act_done>"),
                ):
                    ids, p_len = tokenizer.encode_pair(prefix, suffix, max_text_len=max_text_len)
                    images_list.append(done_img)
                    input_ids_list.append(ids)
                    text_prefix_lens.append(p_len)
                    task_ids.append(task_id)
                break

    tensors = {
        "images": torch.from_numpy(np.stack(images_list, axis=0)),  # (N, 3, 64, 64) float32
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),  # (N, L)
        "text_prefix_lens": torch.tensor(text_prefix_lens, dtype=torch.long),  # (N,)
        "task_ids": torch.tensor(task_ids, dtype=torch.long),  # (N,)
    }
    return jsonl_records, tensors


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 Mini-PaliGemma 4 合一合成数据集")
    parser.add_argument("--train-episodes", type=int, default=260)
    parser.add_argument("--val-episodes", type=int, default=40)
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MiniTokenizer()

    train_records, train_tensors = collect_split(args.train_episodes, seed=42, tokenizer=tok)
    val_records, val_tensors = collect_split(args.val_episodes, seed=2026, tokenizer=tok)

    with open(out_dir / "train_samples.jsonl", "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "val_samples.jsonl", "w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    torch.save(train_tensors, out_dir / "train_tensors.pt")
    torch.save(val_tensors, out_dir / "val_tensors.pt")

    names = {0: "WD", 1: "BBox", 2: "HL", 3: "LL"}
    counts = {names[k]: int((train_tensors["task_ids"] == k).sum()) for k in range(4)}
    print(f"[OK] 训练集共 {len(train_tensors['input_ids'])} 条: {counts}")
    print(f"[OK] 验证集共 {len(val_tensors['input_ids'])} 条")
    print(f"[OK] 数据已保存到: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
