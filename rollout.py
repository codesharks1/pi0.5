"""闭环推理与 GIF 动画导出脚本（搬砖层：已完整实现）。

演示完整的 π0.5 分层闭环：
  1. 给同一个 Mini-PaliGemma 输入 "hl clean table" -> 模型自回归输出当前子任务（如 subtask pick apple）
  2. 把预测出的子任务 + 离散机械爪状态拼成 "ll subtask ... state ..." -> 同一个模型输出下一步离散动作
  3. 动作送入 64x64 桌面环境执行，直到把红苹果放进蓝碗并输出 <act_done>
  4. 同步演示 WD 问答与 BBox 检测，导出可视化闭环 GIF 到 outputs/rollout.gif

运行方式：
    python rollout.py --episodes 20 --seed 123
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch
from PIL import Image, ImageDraw

from env import ACTIONS, DesktopEnv
from model import MiniPaliGemma, MiniPaliGemmaConfig
from tokenizer import MiniTokenizer


def make_annotated_frame(env: DesktopEnv, step: int, hl_text: str, action_text: str) -> Image.Image:
    """将 64x64 画面放大 4 倍到 256x256，并在顶部叠加简洁的 HL/LL 状态栏。"""
    canvas = Image.new("RGB", (256, 308), color=(24, 24, 34))
    scene = env.render_pil().resize((256, 256), resample=Image.NEAREST)
    canvas.paste(scene, (0, 52))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), f"Step {step:02d} | HL: {hl_text}", fill=(180, 235, 255))
    draw.text((8, 28), f"LL Action: {action_text}", fill=(255, 220, 130))
    return canvas


def run_episode(
    model: MiniPaliGemma,
    tok: MiniTokenizer,
    seed: int,
    record_frames: bool = False,
) -> tuple[bool, int, List[Image.Image]]:
    env = DesktopEnv(seed=seed)
    frames: List[Image.Image] = []

    for step in range(40):
        img_t = torch.from_numpy(env.render_chw_float())

        # 1) 高层规划 HL: clean table -> subtask
        hl_prefix = tok.encode_prefix_for_infer("hl clean table")
        hl_ids = model.generate(img_t, hl_prefix, eos_id=tok.eos_id, max_new_tokens=6)
        hl_text = tok.decode(hl_ids)

        # 若预测子任务非法，安全兜底避免 tokenizer 报错
        valid_subtasks = {"subtask pick apple", "subtask place apple in bowl", "subtask done"}
        safe_hl = hl_text if hl_text in valid_subtasks else "subtask pick apple"

        # 2) 底层动作 LL: subtask + state -> discrete action
        ll_prefix_str = f"ll {safe_hl} {env.get_state_text()}"
        ll_prefix = tok.encode_prefix_for_infer(ll_prefix_str)
        ll_ids = model.generate(img_t, ll_prefix, eos_id=tok.eos_id, max_new_tokens=2)
        act_text = tok.decode(ll_ids)
        action = act_text.split()[0] if act_text and act_text.split()[0] in ACTIONS else "<act_done>"

        if record_frames:
            frames.append(make_annotated_frame(env, step, hl_text or "(empty)", action))

        _, done = env.step(action)
        if done:
            if record_frames:
                frames.append(make_annotated_frame(env, step + 1, "subtask done", "SUCCESS!"))
            return True, step + 1, frames
        if action == "<act_done>":
            break

    return False, 40, frames


def main() -> None:
    parser = argparse.ArgumentParser(description="闭环评测并导出抓取动画 GIF")
    parser.add_argument("--ckpt", type=str, default="checkpoints/mini_paligemma.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--gif", type=str, default="outputs/rollout.gif")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = MiniPaliGemmaConfig(**ckpt["config"])
    model = MiniPaliGemma(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tok = MiniTokenizer()

    # 先展示一次 4 合一能力抽查（WD + BBox + HL + LL）
    demo_env = DesktopEnv(seed=args.seed)
    demo_img = torch.from_numpy(demo_env.render_chw_float())
    print("=== 单帧 4 合一能力抽查 ===")
    for prompt in (
        "qa what color is the distractor",
        "detect apple",
        "hl clean table",
        f"ll {demo_env.get_high_level_subtask()} {demo_env.get_state_text()}",
    ):
        out = tok.decode(
            model.generate(demo_img, tok.encode_prefix_for_infer(prompt), eos_id=tok.eos_id, max_new_tokens=6)
        )
        print(f"  Prefix: {prompt:42s} -> Pred: {out}")

    # 闭环成功率评测 + 保存首条成功轨迹 GIF
    successes = 0
    saved_frames: List[Image.Image] = []
    for i in range(args.episodes):
        ok, steps, frames = run_episode(model, tok, seed=args.seed + i, record_frames=(not saved_frames))
        if ok:
            successes += 1
            if not saved_frames and frames:
                saved_frames = frames

    print(f"\n=== 闭环评测结果: {successes}/{args.episodes} ({successes/args.episodes*100:.1f}%) ===")
    if saved_frames:
        gif_path = Path(args.gif)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        saved_frames[0].save(
            gif_path,
            save_all=True,
            append_images=saved_frames[1:],
            duration=260,
            loop=0,
        )
        print(f"[OK] 闭环动画已导出: {gif_path.resolve()}")


if __name__ == "__main__":
    main()
