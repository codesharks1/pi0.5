"""Stage 2 闭环评测与连续轨迹 GIF 导出脚本（搬砖层：已完整实现）。

1:1 复刻 π0.5 论文 Fig. 3 右半边的真实两阶段分层推理：
  1. 左侧 VLM 吃当前图像 + "hl clean table state ..." -> 自回归吐出高层子任务（如 "subtask pick apple"）
  2. 把生成的子任务接回序列末尾，右侧 Action Expert 跑 10 步 Flow Matching Euler 去噪 -> 吐出未来 8 步连续动作块
  3. 采用滚动时域（Receding Horizon）执行前 4 步平滑动作，同时在 GIF 上画出绿色预测轨迹虚线！

运行方式：
    & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\stage2_rollout.py --episodes 20
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image, ImageDraw

from stage2_env import ContinuousDesktopEnv, MAX_STEP_DELTA
from stage2_pi05 import MiniPi05, MiniPi05Config, sample_actions_flow_matching
from tokenizer import MiniTokenizer


def make_trajectory_frame(
    env: ContinuousDesktopEnv,
    step: int,
    subtask: str,
    pred_chunk: np.ndarray,
    status: str = "",
) -> Image.Image:
    """渲染 256x256 连续画面，并叠加绿色未来 8 步 Flow Matching 预测轨迹！"""
    canvas = Image.new("RGB", (256, 312), color=(22, 24, 34))
    scene = env.render_pil().resize((256, 256), resample=Image.NEAREST)
    canvas.paste(scene, (0, 56))
    draw = ImageDraw.Draw(canvas)

    # 在画面上画出未来 8 步预测轨迹曲线
    cy, cx = env.state.gripper_y, env.state.gripper_x
    pts = [(cx * 255.0, 56 + cy * 255.0)]
    for h in range(len(pred_chunk)):
        cy = float(np.clip(cy + np.clip(pred_chunk[h, 0], -1.0, 1.0) * MAX_STEP_DELTA, 0.08, 0.92))
        cx = float(np.clip(cx + np.clip(pred_chunk[h, 1], -1.0, 1.0) * MAX_STEP_DELTA, 0.08, 0.92))
        pts.append((cx * 255.0, 56 + cy * 255.0))
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=(34, 211, 138), width=2)
        px, py = pts[i + 1]
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(250, 204, 21))

    draw.text((8, 6), f"Step {step:02d} | HL: {subtask}", fill=(165, 243, 252))
    grip = "CLOSE" if pred_chunk[0, 2] > 0 else "OPEN"
    draw.text(
        (8, 28),
        status or f"FM 8-step chunk | act0=({pred_chunk[0,0]:+.2f},{pred_chunk[0,1]:+.2f}) {grip}",
        fill=(134, 239, 172),
    )
    return canvas


def run_stage2_episode(
    model: MiniPi05,
    tok: MiniTokenizer,
    device: torch.device,
    seed: int,
    exec_horizon: int = 4,
    num_denoise_steps: int = 10,
    record: bool = False,
) -> tuple[bool, int, List[Image.Image]]:
    env = ContinuousDesktopEnv(seed=seed)
    frames: List[Image.Image] = []
    valid_subtasks = {"subtask pick apple", "subtask place apple in bowl", "subtask done"}

    step_count = 0
    while step_count < 44:
        img_t = torch.from_numpy(env.render_chw_float()).unsqueeze(0).to(device)
        prefix_str = f"hl clean table {env.get_state_text()}"
        prefix_ids = tok.encode_prefix_for_infer(prefix_str)

        # 第 1 步：左侧 VLM 自回归生成高层子任务
        subtask_ids = model.generate_subtask(img_t, prefix_ids, eos_id=tok.eos_id, max_new_tokens=6)
        subtask_str = tok.decode(subtask_ids)
        safe_subtask = subtask_str if subtask_str in valid_subtasks else "subtask pick apple"

        # 第 2 步：把生成的子任务拼回序列，右侧 Action Expert 跑 10 步 Flow Matching 去噪
        full_ids, p_len = tok.encode_pair(prefix_str, safe_subtask, max_text_len=24)
        ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
        p_len_t = torch.tensor([p_len], dtype=torch.long, device=device)
        pred_chunk = (
            sample_actions_flow_matching(
                model, img_t, ids_t, p_len_t, num_steps=num_denoise_steps
            )[0]
            .cpu()
            .numpy()
        )  # (H=8, 3)

        # 第 3 步：滚动执行前 exec_horizon 步连续动作
        for k in range(exec_horizon):
            if record:
                frames.append(make_trajectory_frame(env, step_count, safe_subtask, pred_chunk[k:]))
            _, done = env.step(pred_chunk[k])
            step_count += 1
            if done:
                if record:
                    frames.append(
                        make_trajectory_frame(
                            env, step_count, "subtask done", np.zeros((1, 3)), status="SUCCESS! (Flow Matching)"
                        )
                    )
                return True, step_count, frames
            if step_count >= 44:
                break

    return False, step_count, frames


def main() -> None:
    parser = argparse.ArgumentParser(description="π0.5 Stage 2 闭环评测与连续轨迹 GIF 导出")
    parser.add_argument("--ckpt", type=str, default="checkpoints/stage2_pi05.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--gif", type=str, default="outputs/stage2_rollout.gif")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = MiniPi05Config(**ckpt["config"])
    model = MiniPi05(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tok = MiniTokenizer()

    successes = 0
    saved_frames: List[Image.Image] = []
    for i in range(args.episodes):
        ok, steps, frames = run_stage2_episode(
            model, tok, device, seed=args.seed + i, record=(not saved_frames)
        )
        if ok:
            successes += 1
            if not saved_frames and frames:
                saved_frames = frames

    print(f"=== Stage 2 (π0.5 Flow Matching) 闭环成功率: {successes}/{args.episodes} ({successes/args.episodes*100:.1f}%) ===")
    if saved_frames:
        gif_path = Path(args.gif)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        saved_frames[0].save(
            gif_path,
            save_all=True,
            append_images=saved_frames[1:],
            duration=180,
            loop=0,
        )
        print(f"[OK] 连续轨迹闭环 GIF 已导出: {gif_path.resolve()}")


if __name__ == "__main__":
    main()
