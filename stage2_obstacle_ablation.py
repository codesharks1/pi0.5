"""多模态障碍物真对照实验：Direct MSE 回归 vs 10 步 Flow Matching（10 秒 GPU 实测出图）。

验证你的核心怀疑：「不用 Flow Matching、直接 MSE 回归动作，在多模态障碍物场景下是不是真的会一头撞进障碍物？」

实验设定（极简但 100% 真实训练出来的神经网络）：
  - 起点机械爪在左侧 (x=0.10, y=0.50)，终点目标在右侧 (x=0.90, y=0.50)
  - 桌面正中央有一块红色障碍物：x ∈ [0.38, 0.62], y ∈ [0.36, 0.64]
  - 专家数据集有 2,000 条平滑 16 步连续轨迹：50% 从上方丝滑绕过，50% 从下方丝滑绕过
  - 用【完全相同的神经网络容量与训练轮数】分别训两个策略：
      1) Direct MSE 回归（无 Flow Matching）
      2) 10 步 Flow Matching（直线插值 + u = ω - a + 10 步 Euler 积分）
  - 各自采样 30 条轨迹，统计【撞障碍率】并输出同框对比图：outputs/fm_vs_mse_obstacle.png

运行方式：
    & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\stage2_obstacle_ablation.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw


HORIZON = 16
OBS_X0, OBS_X1 = 0.38, 0.62
OBS_Y0, OBS_Y1 = 0.36, 0.64


def make_bimodal_obstacle_dataset(n: int = 2000, seed: int = 42) -> torch.Tensor:
    """生成 (n, 16, 2) 多模态绕障轨迹：50% 上绕，50% 下绕。"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, HORIZON, dtype=np.float32)  # (16,)
    trajs = np.zeros((n, HORIZON, 2), dtype=np.float32)
    for i in range(n):
        sign = 1.0 if i % 2 == 0 else -1.0  # 50% 下绕 / 50% 上绕
        amp = float(rng.uniform(0.27, 0.34))
        jitter_y = rng.normal(0.0, 0.008, size=HORIZON).astype(np.float32)
        jitter_y[0] = 0.0
        jitter_y[-1] = 0.0
        x = 0.10 + 0.80 * t
        y = 0.50 + sign * amp * np.sin(np.pi * t) + jitter_y
        trajs[i, :, 0] = x
        trajs[i, :, 1] = y
    return torch.from_numpy(trajs)


def check_collision(traj: np.ndarray) -> bool:
    """判断一条 (16, 2) 轨迹是否撞进红色障碍物矩形。"""
    xs, ys = traj[:, 0], traj[:, 1]
    hit = (xs >= OBS_X0) & (xs <= OBS_X1) & (ys >= OBS_Y0) & (ys <= OBS_Y1)
    return bool(np.any(hit))


class TinyTrajectoryNet(nn.Module):
    """极简 MLP：吃 (noisy_traj, tau) -> 预测 (16, 2)（MSE 模式固定喂全 0）。"""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        in_dim = HORIZON * 2 + 1
        out_dim = HORIZON * 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x_traj: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        B = x_traj.shape[0]
        flat = torch.cat([x_traj.reshape(B, -1), tau.reshape(B, 1)], dim=-1)
        return self.net(flat).reshape(B, HORIZON, 2)


def train_and_sample(data: torch.Tensor, mode: str, device: torch.device, steps: int = 2000) -> Tuple[np.ndarray, float]:
    torch.manual_seed(0)
    net = TinyTrajectoryNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    # 归一化到 [-1, 1] 与标准高斯 N(0, I) 尺度对齐
    data_norm = (data.to(device) - 0.5) * 2.0
    N = data_norm.shape[0]

    net.train()
    for _ in range(steps):
        idx = torch.randint(0, N, (128,), device=device)
        gt = data_norm[idx]  # (B, 16, 2)
        opt.zero_grad()
        if mode == "mse":
            # 无 Flow Matching：直接让网络从纯噪声/零输入一步回归真轨迹
            inp = torch.randn_like(gt) * 0.05
            tau = torch.zeros((gt.shape[0], 1, 1), device=device)
            pred = net(inp, tau)
            loss = F.mse_loss(pred, gt)
        else:
            # 严格复刻你写的 TODO 3 Flow Matching 公式
            tau = torch.rand((gt.shape[0], 1, 1), device=device)
            noise = torch.randn_like(gt)
            noisy = tau * gt + (1.0 - tau) * noise
            u = noise - gt
            pred_v = net(noisy, tau)
            loss = F.mse_loss(pred_v, u)
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        M = 30
        if mode == "mse":
            inp = torch.randn((M, HORIZON, 2), device=device) * 0.05
            tau = torch.zeros((M, 1, 1), device=device)
            samples_norm = net(inp, tau).cpu().numpy()
        else:
            # 严格复刻你写的 TODO 4 10 步 Euler 去噪积分
            x = torch.randn((M, HORIZON, 2), device=device)
            dt = 1.0 / 10
            for k in range(10):
                tau = torch.full((M, 1, 1), k * dt, device=device)
                pred_v = net(x, tau)
                x = x - dt * pred_v
            samples_norm = x.cpu().numpy()

    samples = samples_norm * 0.5 + 0.5
    crash_rate = sum(check_collision(tr) for tr in samples) / len(samples)
    return samples, crash_rate


def render_comparison(
    gt: np.ndarray,
    mse_samples: np.ndarray,
    mse_crash: float,
    fm_samples: np.ndarray,
    fm_crash: float,
    out_path: Path,
) -> None:
    W, H = 860, 460
    img = Image.new("RGB", (W, H), (18, 22, 32))
    draw = ImageDraw.Draw(img)

    panels = [
        (30, f"Direct MSE (No FM) | Crash: {mse_crash*100:.0f}%", mse_samples, (248, 113, 113)),
        (450, f"Flow Matching (10-step) | Crash: {fm_crash*100:.0f}%", fm_samples, (52, 211, 153)),
    ]
    box_w, box_h = 380, 380
    top = 56

    for ox, title, samples, color in panels:
        draw.text((ox, 18), title, fill=color)
        draw.rectangle([ox, top, ox + box_w, top + box_h], fill=(26, 31, 46), outline=(71, 85, 105), width=2)

        def to_px(pt: np.ndarray) -> Tuple[float, float]:
            return ox + float(pt[0]) * box_w, top + float(pt[1]) * box_h

        # 浅灰背景：真实专家双模态演示轨迹（上下绕各一半）
        for i in range(min(40, len(gt))):
            pts = [to_px(p) for p in gt[i]]
            draw.line(pts, fill=(75, 85, 110), width=1)

        # 红色中置障碍物
        rx0, ry0 = ox + OBS_X0 * box_w, top + OBS_Y0 * box_h
        rx1, ry1 = ox + OBS_X1 * box_w, top + OBS_Y1 * box_h
        draw.rectangle([rx0, ry0, rx1, ry1], fill=(185, 28, 28), outline=(252, 165, 165), width=2)
        draw.text((rx0 + 16, (ry0 + ry1) / 2 - 6), "OBSTACLE", fill=(255, 235, 235))

        # 起点与终点
        sx, sy = to_px(np.array([0.10, 0.50]))
        gx, gy = to_px(np.array([0.90, 0.50]))
        draw.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=(96, 165, 250))
        draw.ellipse([gx - 6, gy - 6, gx + 6, gy + 6], fill=(250, 204, 21))

        # 模型预测的 30 条轨迹
        for tr in samples:
            pts = [to_px(p) for p in tr]
            c = (239, 68, 68) if check_collision(tr) else (52, 211, 153)
            draw.line(pts, fill=c, width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = make_bimodal_obstacle_dataset()
    mse_samples, mse_crash = train_and_sample(data, "mse", device)
    fm_samples, fm_crash = train_and_sample(data, "fm", device)

    print(f"[Direct MSE (无 Flow Matching)] 30 条轨迹撞障碍率: {mse_crash*100:.1f}%")
    print(f"[Flow Matching (10 步 Euler) ] 30 条轨迹撞障碍率: {fm_crash*100:.1f}%")

    out_path = Path("outputs/fm_vs_mse_obstacle.png")
    render_comparison(data.numpy(), mse_samples, mse_crash, fm_samples, fm_crash, out_path)
    print(f"[OK] 同框实测对比图已保存: {out_path.resolve()}")


if __name__ == "__main__":
    main()
