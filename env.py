"""64x64 2D 合成桌面机械臂环境（搬砖层：已完整实现）。

场景元素：
- 浅灰木纹感桌面（64x64 RGB）
- 红色圆形苹果 (apple)
- 蓝色圆环/实心碗 (bowl)
- 1 个随机颜色（绿/黄）的方块干扰物 (distractor)
- 灰色/深蓝机械爪 (gripper)，含张开 (open) 与闭合抓取 (closed) 两种视觉状态

坐标系约定：
- 归一化坐标 (y, x) ∈ [0, 1]，与 PaliGemma <loc> (ymin, xmin, ymax, xmax) 保持一致
- 网格离散化：16x16 格（每格 4 像素），对应 <loc00> ~ <loc15>
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

IMG_SIZE = 64
GRID_SIZE = 16  # 16 bins => <loc00> .. <loc15>, 每格 4px
CELL_PX = IMG_SIZE // GRID_SIZE  # 4

ACTIONS = (
    "<act_up>",
    "<act_down>",
    "<act_left>",
    "<act_right>",
    "<act_close>",
    "<act_open>",
    "<act_done>",
)


def loc_token(idx: int) -> str:
    idx = max(0, min(GRID_SIZE - 1, int(idx)))
    return f"<loc{idx:02d}>"


def parse_loc_token(tok: str) -> int:
    if tok.startswith("<loc") and tok.endswith(">"):
        return int(tok[4:-1])
    raise ValueError(f"Invalid loc token: {tok}")


@dataclass
class DesktopState:
    """用 16x16 网格坐标表示桌面完整状态（行 y, 列 x）。"""

    apple_y: int
    apple_x: int
    bowl_y: int
    bowl_x: int
    distractor_y: int
    distractor_x: int
    distractor_color: str  # "green" or "yellow"
    gripper_y: int
    gripper_x: int
    gripper_closed: bool = False
    holding_apple: bool = False
    apple_in_bowl: bool = False


class DesktopEnv:
    """最小 64x64 桌面抓取环境，用于 4 合一训练数据生成与闭环推理。"""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.state: DesktopState = self.reset(seed)

    def reset(self, seed: int | None = None) -> DesktopState:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # 在 [2, 13] 范围内采样，确保绘制物体不越界且相互保持间距
        coords: List[Tuple[int, int]] = []
        while len(coords) < 4:
            y = int(self.rng.integers(2, GRID_SIZE - 2))
            x = int(self.rng.integers(2, GRID_SIZE - 2))
            if all(abs(y - cy) + abs(x - cx) >= 4 for cy, cx in coords):
                coords.append((y, x))

        (ay, ax), (by, bx), (dy, dx), (gy, gx) = coords
        dcolor = "green" if self.rng.random() < 0.5 else "yellow"
        self.state = DesktopState(
            apple_y=ay,
            apple_x=ax,
            bowl_y=by,
            bowl_x=bx,
            distractor_y=dy,
            distractor_x=dx,
            distractor_color=dcolor,
            gripper_y=gy,
            gripper_x=gx,
            gripper_closed=False,
            holding_apple=False,
            apple_in_bowl=False,
        )
        return self.state

    def step(self, action: str) -> Tuple[DesktopState, bool]:
        """执行单步离散动作，返回 (新状态, 是否任务完成)。"""
        s = self.state
        if action == "<act_up>":
            s.gripper_y = max(1, s.gripper_y - 1)
        elif action == "<act_down>":
            s.gripper_y = min(GRID_SIZE - 2, s.gripper_y + 1)
        elif action == "<act_left>":
            s.gripper_x = max(1, s.gripper_x - 1)
        elif action == "<act_right>":
            s.gripper_x = min(GRID_SIZE - 2, s.gripper_x + 1)
        elif action == "<act_close>":
            s.gripper_closed = True
            if abs(s.gripper_y - s.apple_y) <= 1 and abs(s.gripper_x - s.apple_x) <= 1:
                s.holding_apple = True
                s.apple_in_bowl = False
        elif action == "<act_open>":
            s.gripper_closed = False
            if s.holding_apple:
                s.holding_apple = False
                if abs(s.apple_y - s.bowl_y) <= 1 and abs(s.apple_x - s.bowl_x) <= 1:
                    s.apple_y, s.apple_x = s.bowl_y, s.bowl_x
                    s.apple_in_bowl = True
        elif action == "<act_done>":
            pass

        if s.holding_apple:
            s.apple_y = s.gripper_y
            s.apple_x = s.gripper_x

        done = s.apple_in_bowl and not s.holding_apple
        return s, done

    def get_high_level_subtask(self) -> str:
        """π0.5 高层语义规划真值：clean table -> 拆解当前子任务。"""
        s = self.state
        if s.apple_in_bowl and not s.holding_apple:
            return "subtask done"
        if not s.holding_apple:
            return "subtask pick apple"
        return "subtask place apple in bowl"

    def get_expert_action(self) -> str:
        """专家策略：根据当前状态输出下一步底层离散动作。"""
        s = self.state
        if s.apple_in_bowl and not s.holding_apple:
            return "<act_done>"

        if not s.holding_apple:
            # 先移动到苹果位置，再闭合抓取
            if s.gripper_y > s.apple_y:
                return "<act_up>"
            if s.gripper_y < s.apple_y:
                return "<act_down>"
            if s.gripper_x > s.apple_x:
                return "<act_left>"
            if s.gripper_x < s.apple_x:
                return "<act_right>"
            return "<act_close>"
        else:
            # 抓着苹果移动到碗上方，再松开
            if s.gripper_y > s.bowl_y:
                return "<act_up>"
            if s.gripper_y < s.bowl_y:
                return "<act_down>"
            if s.gripper_x > s.bowl_x:
                return "<act_left>"
            if s.gripper_x < s.bowl_x:
                return "<act_right>"
            return "<act_open>"

    def get_state_text(self) -> str:
        """将机器人本体状态离散化为文本 token（对应 π0.5 离散 State 输入）。"""
        s = self.state
        grip_str = "closed" if s.gripper_closed else "open"
        return f"state {loc_token(s.gripper_y)} {loc_token(s.gripper_x)} {grip_str}"

    def get_bbox_tokens(self, target: str) -> str:
        """返回 PaliGemma 格式的 4 坐标检测框: <ymin> <xmin> <ymax> <xmax> <label>。"""
        s = self.state
        if target == "apple":
            cy, cx, r = s.apple_y, s.apple_x, 1
        elif target == "bowl":
            cy, cx, r = s.bowl_y, s.bowl_x, 2
        elif target == "distractor":
            cy, cx, r = s.distractor_y, s.distractor_x, 1
        else:
            raise ValueError(f"Unknown target: {target}")
        return (
            f"{loc_token(cy - r)} {loc_token(cx - r)} "
            f"{loc_token(cy + r)} {loc_token(cx + r)} {target}"
        )

    def render_array(self) -> np.ndarray:
        """渲染 (64, 64, 3) uint8 RGB 图像。"""
        s = self.state
        img = np.full((IMG_SIZE, IMG_SIZE, 3), fill_value=(238, 234, 226), dtype=np.uint8)

        # 桌面微弱网格线（增加视觉空间锚点，方便 Mini-SigLIP 定位）
        img[::8, :, :] = np.clip(img[::8, :, :].astype(np.int16) - 10, 0, 255).astype(np.uint8)
        img[:, ::8, :] = np.clip(img[:, ::8, :].astype(np.int16) - 10, 0, 255).astype(np.uint8)

        yy, xx = np.ogrid[:IMG_SIZE, :IMG_SIZE]

        # 1. 画蓝色碗 (bowl)
        by_px = s.bowl_y * CELL_PX + CELL_PX // 2
        bx_px = s.bowl_x * CELL_PX + CELL_PX // 2
        dist_bowl = (yy - by_px) ** 2 + (xx - bx_px) ** 2
        img[dist_bowl <= 7**2] = (55, 115, 220)
        img[dist_bowl <= 4**2] = (185, 210, 245)

        # 2. 画干扰物方块 (distractor: green or yellow)
        dy_px = s.distractor_y * CELL_PX + CELL_PX // 2
        dx_px = s.distractor_x * CELL_PX + CELL_PX // 2
        d_rgb = (65, 185, 95) if s.distractor_color == "green" else (235, 195, 45)
        y0, y1 = max(0, dy_px - 4), min(IMG_SIZE, dy_px + 5)
        x0, x1 = max(0, dx_px - 4), min(IMG_SIZE, dx_px + 5)
        img[y0:y1, x0:x1] = d_rgb

        # 3. 画红苹果 (apple)
        ay_px = s.apple_y * CELL_PX + CELL_PX // 2
        ax_px = s.apple_x * CELL_PX + CELL_PX // 2
        dist_apple = (yy - ay_px) ** 2 + (xx - ax_px) ** 2
        img[dist_apple <= 4**2] = (225, 50, 50)
        if ay_px - 4 >= 0:
            img[max(0, ay_px - 5) : ay_px - 3, max(0, ax_px - 1) : min(IMG_SIZE, ax_px + 1)] = (
                40,
                140,
                50,
            )

        # 4. 画机械爪 (gripper): 顶部细杆 + 两侧夹指（张开宽 / 闭合窄）
        gy_px = s.gripper_y * CELL_PX + CELL_PX // 2
        gx_px = s.gripper_x * CELL_PX + CELL_PX // 2
        # 机械臂连杆
        img[0 : max(1, gy_px - 3), max(0, gx_px - 1) : min(IMG_SIZE, gx_px + 2)] = (90, 95, 110)
        # 爪座
        jaw_half = 3 if s.gripper_closed else 6
        jaw_color = (40, 45, 65) if s.gripper_closed else (70, 80, 100)
        img[
            max(0, gy_px - 4) : max(0, gy_px - 1),
            max(0, gx_px - jaw_half) : min(IMG_SIZE, gx_px + jaw_half + 1),
        ] = jaw_color
        # 左右夹指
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
        """返回 (3, 64, 64) float32，数值范围 [0, 1]。"""
        arr = self.render_array().astype(np.float32) / 255.0
        return np.transpose(arr, (2, 0, 1))

    def snapshot_dict(self) -> Dict:
        s = self.state
        return {
            "apple": [s.apple_y, s.apple_x],
            "bowl": [s.bowl_y, s.bowl_x],
            "distractor": [s.distractor_y, s.distractor_x, s.distractor_color],
            "gripper": [s.gripper_y, s.gripper_x, s.gripper_closed, s.holding_apple],
            "apple_in_bowl": s.apple_in_bowl,
        }
