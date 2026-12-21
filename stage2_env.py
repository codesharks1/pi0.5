"""Stage 2 连续 64x64 桌面机械臂环境（搬砖层：已完整实现）。

相比 Stage 1 的 16x16 离散格，本环境升级为连续动作空间：
- 物体位置 (y, x) ∈ [0.15, 0.85]（归一化图像坐标）
- 动作块 Action Chunk: (H=8, action_dim=3)
  每一步连续动作 a = [dy, dx, grip_cmd]：
    - dy, dx ∈ [-0.12, 0.12]：机械爪单步连续位移（归一化到 [-1, 1] 供 Flow Matching 学习）
    - grip_cmd ∈ [-1, +1]：> 0 表示闭合夹爪，<= 0 表示张开夹爪
- 专家策略输出平滑连续轨迹，可直观看到 Action Chunk 的弧线规划与 Flow Matching 去噪效果。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image

from env import GRID_SIZE, IMG_SIZE, loc_token

ACTION_DIM = 3  # [dy_norm, dx_norm, grip_cmd]
CHUNK_SIZE = 8  # H = 8 步未来动作块
MAX_STEP_DELTA = 0.08  # 单步最大归一化位移（约 5.1 像素）


@dataclass
class ContinuousDesktopState:
    apple_y: float
    apple_x: float
    bowl_y: float
    bowl_x: float
    distractor_y: float
    distractor_x: float
    distractor_color: str
    gripper_y: float
    gripper_x: float
    gripper_closed: bool = False
    holding_apple: bool = False
    apple_in_bowl: bool = False


class ContinuousDesktopEnv:
    """连续坐标桌面抓放环境，用于 π0 / π0.5 Stage 2 Flow Matching 训练与闭环评测。"""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.state: ContinuousDesktopState = self.reset(seed)

    def reset(self, seed: int | None = None) -> ContinuousDesktopState:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        pts: List[Tuple[float, float]] = []
        while len(pts) < 4:
            y = float(self.rng.uniform(0.18, 0.82))
            x = float(self.rng.uniform(0.18, 0.82))
            if all(np.hypot(y - py, x - px) >= 0.24 for py, px in pts):
                pts.append((y, x))

        (ay, ax), (by, bx), (dy, dx), (gy, gx) = pts
        dcolor = "green" if self.rng.random() < 0.5 else "yellow"
        self.state = ContinuousDesktopState(
            apple_y=ay,
            apple_x=ax,
            bowl_y=by,
            bowl_x=bx,
            distractor_y=dy,
            distractor_x=dx,
            distractor_color=dcolor,
            gripper_y=gy,
            gripper_x=gx,
        )
        return self.state

    def step(self, action: np.ndarray) -> Tuple[ContinuousDesktopState, bool]:
        """执行单步连续动作 action=[dy_norm, dx_norm, grip_cmd] ∈ [-1, 1]^3。"""
        s = self.state
        dy = float(np.clip(action[0], -1.0, 1.0)) * MAX_STEP_DELTA
        dx = float(np.clip(action[1], -1.0, 1.0)) * MAX_STEP_DELTA
        grip_cmd = float(action[2])

        s.gripper_y = float(np.clip(s.gripper_y + dy, 0.08, 0.92))
        s.gripper_x = float(np.clip(s.gripper_x + dx, 0.08, 0.92))

        want_close = grip_cmd > 0.0
        if want_close and not s.gripper_closed:
            s.gripper_closed = True
            if np.hypot(s.gripper_y - s.apple_y, s.gripper_x - s.apple_x) <= 0.075:
                s.holding_apple = True
                s.apple_in_bowl = False
        elif not want_close and s.gripper_closed:
            s.gripper_closed = False
            if s.holding_apple:
                s.holding_apple = False
                if np.hypot(s.apple_y - s.bowl_y, s.apple_x - s.bowl_x) <= 0.10:
                    s.apple_y, s.apple_x = s.bowl_y, s.bowl_x
                    s.apple_in_bowl = True

        if s.holding_apple:
            s.apple_y = s.gripper_y
            s.apple_x = s.gripper_x

        done = s.apple_in_bowl and not s.holding_apple
        return s, done

    def get_high_level_subtask(self) -> str:
        s = self.state
        if s.apple_in_bowl and not s.holding_apple:
            return "subtask done"
        if not s.holding_apple:
            return "subtask pick apple"
        return "subtask place apple in bowl"

    def get_state_text(self) -> str:
        """π0.5 原版约定：将连续本体状态离散化为文本 token 喂给左侧 VLM。"""
        s = self.state
        gy_bin = int(np.clip(round(s.gripper_y * (GRID_SIZE - 1)), 0, GRID_SIZE - 1))
        gx_bin = int(np.clip(round(s.gripper_x * (GRID_SIZE - 1)), 0, GRID_SIZE - 1))
        grip_str = "closed" if s.gripper_closed else "open"
        return f"state {loc_token(gy_bin)} {loc_token(gx_bin)} {grip_str}"

    def expert_single_action(self) -> np.ndarray:
        """确定性平滑连续专家策略，返回归一化到 [-1, 1]^3 的单步动作。"""
        s = self.state
        if s.apple_in_bowl and not s.holding_apple:
            return np.array([0.0, 0.0, -1.0], dtype=np.float32)

        if not s.holding_apple:
            ty, tx = s.apple_y, s.apple_x
            dist = float(np.hypot(ty - s.gripper_y, tx - s.gripper_x))
            if dist <= 0.035:
                return np.array([0.0, 0.0, 1.0], dtype=np.float32)  # 到达苹果，闭合抓取
            step_len = min(MAX_STEP_DELTA * 0.85, dist)
            dy = (ty - s.gripper_y) / dist * step_len / MAX_STEP_DELTA
            dx = (tx - s.gripper_x) / dist * step_len / MAX_STEP_DELTA
            return np.array([dy, dx, -1.0], dtype=np.float32)
        else:
            ty, tx = s.bowl_y, s.bowl_x
            dist = float(np.hypot(ty - s.gripper_y, tx - s.gripper_x))
            if dist <= 0.045:
                return np.array([0.0, 0.0, -1.0], dtype=np.float32)  # 到达碗上方，松开
            step_len = min(MAX_STEP_DELTA * 0.85, dist)
            dy = (ty - s.gripper_y) / dist * step_len / MAX_STEP_DELTA
            dx = (tx - s.gripper_x) / dist * step_len / MAX_STEP_DELTA
            return np.array([dy, dx, 1.0], dtype=np.float32)

    def render_array(self) -> np.ndarray:
        """渲染 (64, 64, 3) uint8 RGB 桌面图像。"""
        s = self.state
        img = np.full((IMG_SIZE, IMG_SIZE, 3), fill_value=(238, 234, 226), dtype=np.uint8)
        img[::8, :, :] = np.clip(img[::8, :, :].astype(np.int16) - 10, 0, 255).astype(np.uint8)
        img[:, ::8, :] = np.clip(img[:, ::8, :].astype(np.int16) - 10, 0, 255).astype(np.uint8)

        yy, xx = np.ogrid[:IMG_SIZE, :IMG_SIZE]

        # 1. 蓝碗
        by_px, bx_px = int(round(s.bowl_y * (IMG_SIZE - 1))), int(round(s.bowl_x * (IMG_SIZE - 1)))
        dist_bowl = (yy - by_px) ** 2 + (xx - bx_px) ** 2
        img[dist_bowl <= 7**2] = (55, 115, 220)
        img[dist_bowl <= 4**2] = (185, 210, 245)

        # 2. 干扰方块
        dy_px = int(round(s.distractor_y * (IMG_SIZE - 1)))
        dx_px = int(round(s.distractor_x * (IMG_SIZE - 1)))
        d_rgb = (65, 185, 95) if s.distractor_color == "green" else (235, 195, 45)
        img[
            max(0, dy_px - 4) : min(IMG_SIZE, dy_px + 5),
            max(0, dx_px - 4) : min(IMG_SIZE, dx_px + 5),
        ] = d_rgb

        # 3. 红苹果
        ay_px = int(round(s.apple_y * (IMG_SIZE - 1)))
        ax_px = int(round(s.apple_x * (IMG_SIZE - 1)))
        dist_apple = (yy - ay_px) ** 2 + (xx - ax_px) ** 2
        img[dist_apple <= 4**2] = (225, 50, 50)
        if ay_px - 4 >= 0:
            img[max(0, ay_px - 5) : ay_px - 3, max(0, ax_px - 1) : min(IMG_SIZE, ax_px + 1)] = (
                40,
                140,
                50,
            )

        # 4. 机械爪
        gy_px = int(round(s.gripper_y * (IMG_SIZE - 1)))
        gx_px = int(round(s.gripper_x * (IMG_SIZE - 1)))
        img[0 : max(1, gy_px - 3), max(0, gx_px - 1) : min(IMG_SIZE, gx_px + 2)] = (90, 95, 110)
        jaw_half = 3 if s.gripper_closed else 6
        jaw_color = (40, 45, 65) if s.gripper_closed else (70, 80, 100)
        img[
            max(0, gy_px - 4) : max(0, gy_px - 1),
            max(0, gx_px - jaw_half) : min(IMG_SIZE, gx_px + jaw_half + 1),
        ] = jaw_color
        for side in (-jaw_half, jaw_half):
            jx = gx_px + side
            if 0 <= jx < IMG_SIZE:
                img[
                    max(0, gy_px - 2) : min(IMG_SIZE, gy_px + 5),
                    max(0, jx - 1) : min(IMG_SIZE, jx + 2),
                ] = jaw_color
        return img

    def render_pil(self) -> Image.Image:
        return Image.fromarray(self.render_array(), mode="RGB")

    def render_chw_float(self) -> np.ndarray:
        arr = self.render_array().astype(np.float32) / 255.0
        return np.transpose(arr, (2, 0, 1))
