"""Mini-PaliGemma + π0.5 左大脑 交互式拷问台（零额外依赖，单文件本地 Web UI）。

启动方式：
    python playground.py
然后在浏览器打开：
    http://127.0.0.1:7860

功能：
1. 实时展示当前 64x64 合成桌面画面（放大至 256x256 清晰像素风），支持随机换局 & 手动遥控机械爪
2. 点击快捷问题或自由输入词表内 Prompt，实时向你训练好的 Mini-PaliGemma 提问（WD / BBox / HL / LL）
3. 提问 detect 时，自动把模型预测的 <loc> 检测框画在画面上（绿色虚框=真值参考，青色实框=模型预测）
4. 透视模型内部：把每一步生成的 Top-5 候选词与 Softmax 概率条实时可视化
5. 一键让模型自己执行 1 步闭环（HL 拆子任务 -> LL 选动作 -> 环境执行），随时暂停拷问
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from env import ACTIONS, CELL_PX, DesktopEnv, parse_loc_token
from model import MiniPaliGemma, MiniPaliGemmaConfig
from tokenizer import MiniTokenizer


@torch.no_grad()
def generate_with_trace(
    model: MiniPaliGemma,
    image: torch.Tensor,
    prefix_ids: List[int],
    tok: MiniTokenizer,
    max_new_tokens: int = 8,
    top_k: int = 5,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """贪心自回归解码，同时记录每一步的 Top-K Softmax 概率分布。"""
    model.eval()
    device = next(model.parameters()).device
    img = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)
    cur_ids = list(prefix_ids)
    prefix_len_tensor = torch.tensor([len(prefix_ids)], dtype=torch.long, device=device)

    generated: List[int] = []
    trace: List[Dict[str, Any]] = []

    for step in range(max_new_tokens):
        ids_t = torch.tensor([cur_ids], dtype=torch.long, device=device)
        logits = model.forward(img, ids_t, prefix_len_tensor)
        last_logits = logits[0, -1]  # (V,)
        probs = F.softmax(last_logits, dim=-1)
        top_probs, top_ids = torch.topk(probs, k=min(top_k, probs.numel()))

        next_id = int(top_ids[0].item())
        candidates = [
            {
                "token": tok.itos[int(tid.item())],
                "prob": round(float(tp.item()), 4),
                "logit": round(float(last_logits[int(tid.item())].item()), 2),
            }
            for tid, tp in zip(top_ids, top_probs)
        ]
        trace.append(
            {
                "step": step + 1,
                "chosen": tok.itos[next_id],
                "candidates": candidates,
            }
        )
        if next_id == tok.eos_id:
            break
        generated.append(next_id)
        cur_ids.append(next_id)

    return generated, trace


def parse_bbox_from_text(text: str) -> Optional[Tuple[int, int, int, int, str]]:
    """尝试从模型输出中解析 <ymin> <xmin> <ymax> <xmax> [label]。"""
    parts = text.strip().split()
    if len(parts) < 4:
        return None
    try:
        y0 = parse_loc_token(parts[0])
        x0 = parse_loc_token(parts[1])
        y1 = parse_loc_token(parts[2])
        x1 = parse_loc_token(parts[3])
    except ValueError:
        return None
    label = parts[4] if len(parts) >= 5 else ""
    return (y0, x0, y1, x1, label)


def render_scene_base64(
    env: DesktopEnv,
    pred_bbox: Optional[Tuple[int, int, int, int, str]] = None,
    gt_bbox: Optional[Tuple[int, int, int, int, str]] = None,
) -> str:
    """渲染 256x256 场景图并叠加可选的检测框，返回 data:image/png;base64 字符串。"""
    scale = 4
    img = env.render_pil().resize((256, 256), resample=Image.NEAREST)
    draw = ImageDraw.Draw(img)

    def _box_px(y0: int, x0: int, y1: int, x1: int) -> Tuple[int, int, int, int]:
        px_x0 = max(0, min(255, x0 * CELL_PX * scale))
        px_y0 = max(0, min(255, y0 * CELL_PX * scale))
        px_x1 = max(0, min(255, (x1 + 1) * CELL_PX * scale - 1))
        px_y1 = max(0, min(255, (y1 + 1) * CELL_PX * scale - 1))
        if px_x1 < px_x0:
            px_x0, px_x1 = px_x1, px_x0
        if px_y1 < px_y0:
            px_y0, px_y1 = px_y1, px_y0
        return (px_x0, px_y0, px_x1, px_y1)

    if gt_bbox is not None:
        gx0, gy0, gx1, gy1 = _box_px(gt_bbox[0], gt_bbox[1], gt_bbox[2], gt_bbox[3])
        draw.rectangle([gx0, gy0, gx1, gy1], outline=(34, 197, 94), width=2)

    if pred_bbox is not None:
        px0, py0, px1, py1 = _box_px(pred_bbox[0], pred_bbox[1], pred_bbox[2], pred_bbox[3])
        draw.rectangle([px0, py0, px1, py1], outline=(0, 229, 255), width=3)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class PlaygroundState:
    def __init__(self, ckpt_path: str) -> None:
        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = MiniTokenizer()

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        cfg = MiniPaliGemmaConfig(**ckpt["config"])
        self.model = MiniPaliGemma(cfg).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.seed = 1000
        self.step_count = 0
        self.done = False
        self.env = DesktopEnv(seed=self.seed)
        self.last_pred_bbox: Optional[Tuple[int, int, int, int, str]] = None
        self.last_gt_bbox: Optional[Tuple[int, int, int, int, str]] = None

    def snapshot_payload(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        s = self.env.state
        payload: Dict[str, Any] = {
            "image": render_scene_base64(self.env, self.last_pred_bbox, self.last_gt_bbox),
            "seed": self.seed,
            "step": self.step_count,
            "done": self.done,
            "state_text": self.env.get_state_text(),
            "gt_hl": self.env.get_high_level_subtask(),
            "gt_ll": self.env.get_expert_action(),
            "snapshot": self.env.snapshot_dict(),
            "ll_default_prompt": f"ll {self.env.get_high_level_subtask()} {self.env.get_state_text()}",
            "device": str(self.device),
            "vocab": self.tok.itos,
            "holding_apple": s.holding_apple,
            "apple_in_bowl": s.apple_in_bowl,
        }
        if extra:
            payload.update(extra)
        return payload

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            self.seed = (self.seed + 1) if seed is None else int(seed)
            self.env = DesktopEnv(seed=self.seed)
            self.step_count = 0
            self.done = False
            self.last_pred_bbox = None
            self.last_gt_bbox = None
            return self.snapshot_payload()

    def ask(self, prompt: str, max_new_tokens: int = 8) -> Dict[str, Any]:
        prompt = prompt.strip()
        with self.lock:
            if not prompt:
                return self.snapshot_payload({"error": "Prompt 不能为空！"})
            try:
                prefix_ids = self.tok.encode_prefix_for_infer(prompt)
            except KeyError as e:
                return self.snapshot_payload(
                    {
                        "error": (
                            f"词表里没有这个词：{e}。"
                            "（本模型只有右侧列出的 61 个词表 token，只能用这些词拼问题哦！）"
                        )
                    }
                )

            img_t = torch.from_numpy(self.env.render_chw_float())
            gen_ids, trace = generate_with_trace(
                self.model, img_t, prefix_ids, self.tok, max_new_tokens=max_new_tokens
            )
            pred_text = self.tok.decode(gen_ids)

            # 尝试识别真值与检测框可视化
            gt_hint = self._infer_ground_truth(prompt)
            self.last_pred_bbox = parse_bbox_from_text(pred_text)
            self.last_gt_bbox = (
                parse_bbox_from_text(gt_hint) if (gt_hint and prompt.startswith("detect ")) else None
            )

            return self.snapshot_payload(
                {
                    "prompt": prompt,
                    "pred": pred_text or "(empty)",
                    "gt_hint": gt_hint,
                    "trace": trace,
                }
            )

    def manual_step(self, action: str) -> Dict[str, Any]:
        with self.lock:
            if action not in ACTIONS:
                return self.snapshot_payload({"error": f"无效动作: {action}"})
            _, done = self.env.step(action)
            self.step_count += 1
            self.done = done
            self.last_pred_bbox = None
            self.last_gt_bbox = None
            return self.snapshot_payload({"manual_action": action})

    def auto_step(self) -> Dict[str, Any]:
        with self.lock:
            img_t = torch.from_numpy(self.env.render_chw_float())

            # 1) HL 规划
            hl_prefix = self.tok.encode_prefix_for_infer("hl clean table")
            hl_ids, hl_trace = generate_with_trace(self.model, img_t, hl_prefix, self.tok, max_new_tokens=6)
            hl_text = self.tok.decode(hl_ids)
            valid_subtasks = {"subtask pick apple", "subtask place apple in bowl", "subtask done"}
            safe_hl = hl_text if hl_text in valid_subtasks else "subtask pick apple"

            # 2) LL 底层动作
            ll_prompt = f"ll {safe_hl} {self.env.get_state_text()}"
            ll_prefix = self.tok.encode_prefix_for_infer(ll_prompt)
            ll_ids, ll_trace = generate_with_trace(self.model, img_t, ll_prefix, self.tok, max_new_tokens=2)
            act_text = self.tok.decode(ll_ids)
            action = act_text.split()[0] if act_text and act_text.split()[0] in ACTIONS else "<act_done>"

            _, done = self.env.step(action)
            self.step_count += 1
            self.done = done
            self.last_pred_bbox = None
            self.last_gt_bbox = None

            return self.snapshot_payload(
                {
                    "prompt": f"[自动闭环] HL -> {hl_text}  |  {ll_prompt}",
                    "pred": action,
                    "gt_hint": f"HL真值: {self.env.get_high_level_subtask()}",
                    "trace": ll_trace,
                    "hl_pred": hl_text,
                    "ll_pred": action,
                }
            )

    def _infer_ground_truth(self, prompt: str) -> Optional[str]:
        s = self.env.state
        if prompt == "qa what color is the distractor":
            return s.distractor_color
        if prompt == "qa is gripper holding apple":
            return "yes" if s.holding_apple else "no"
        if prompt == "qa where is the bowl":
            return "left" if s.bowl_x < 8 else "right"
        if prompt == "qa where is the apple":
            return "left" if s.apple_x < 8 else "right"
        if prompt in ("detect apple", "detect bowl", "detect distractor"):
            return self.env.get_bbox_tokens(prompt.split()[1])
        if prompt == "hl clean table":
            return self.env.get_high_level_subtask()
        if prompt.startswith("ll "):
            return self.env.get_expert_action()
        return None


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Mini-PaliGemma + π0.5 交互拷问台</title>
<style>
  :root {
    --bg: #0f111a;
    --card: #181b28;
    --border: #2a2f45;
    --text: #e6e9f5;
    --muted: #8b93b3;
    --accent: #38bdf8;
    --accent2: #a78bfa;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Microsoft YaHei", sans-serif;
  }
  .container { max-width: 1120px; margin: 0 auto; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 18px; padding-bottom: 12px; border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0; font-size: 20px; letter-spacing: 0.3px; }
  .badge {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.14); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .grid { display: grid; grid-template-columns: 340px 1fr; gap: 18px; align-items: start; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px;
  }
  .card h2 { margin: 0 0 12px 0; font-size: 14px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .scene-wrap {
    display: flex; flex-direction: column; align-items: center; gap: 10px;
  }
  #sceneImg {
    width: 256px; height: 256px; border-radius: 8px;
    border: 2px solid var(--border); image-rendering: pixelated; background: #111;
  }
  .legend { font-size: 12px; color: var(--muted); display: flex; gap: 12px; flex-wrap: wrap; justify-content: center; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
  .status-box {
    width: 100%; background: #111420; border: 1px solid var(--border);
    border-radius: 8px; padding: 10px; font-family: Consolas, monospace; font-size: 12px; line-height: 1.6;
  }
  .controls { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; width: 100%; margin-top: 8px; }
  button {
    cursor: pointer; border: 1px solid var(--border); background: #22263a; color: var(--text);
    padding: 8px 10px; border-radius: 8px; font-size: 13px; transition: all 0.12s;
  }
  button:hover { background: #2d334d; border-color: var(--accent); }
  button.primary { background: linear-gradient(135deg, #0284c7, #6366f1); border: none; font-weight: 600; }
  button.primary:hover { filter: brightness(1.12); }
  button.green { background: rgba(52, 211, 153, 0.16); border-color: rgba(52, 211, 153, 0.45); color: var(--green); }
  button.green:hover { background: rgba(52, 211, 153, 0.28); }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
  .prompt-input-row { display: flex; gap: 8px; margin-bottom: 12px; }
  input[type="text"] {
    flex: 1; background: #111420; border: 1px solid var(--border); color: var(--text);
    padding: 10px 12px; border-radius: 8px; font-family: Consolas, monospace; font-size: 14px; outline: none;
  }
  input[type="text"]:focus { border-color: var(--accent); }
  .preset-group { margin-bottom: 12px; }
  .preset-label { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .pill {
    font-size: 12px; padding: 5px 10px; border-radius: 999px;
    background: #131726; border: 1px solid var(--border); color: #cbd5f5;
    font-family: Consolas, monospace;
  }
  .pill:hover { border-color: var(--accent2); color: #fff; }
  .answer-card {
    background: #111420; border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; margin-top: 12px;
  }
  .answer-main { font-size: 20px; font-weight: 700; color: var(--accent); font-family: Consolas, monospace; margin: 6px 0; }
  .answer-meta { font-size: 12px; color: var(--muted); font-family: Consolas, monospace; }
  .error-box {
    margin-top: 10px; padding: 10px 12px; border-radius: 8px;
    background: rgba(248, 113, 113, 0.12); border: 1px solid rgba(248, 113, 113, 0.4);
    color: var(--red); font-size: 13px; display: none;
  }
  .trace-wrap { margin-top: 14px; display: flex; flex-direction: column; gap: 10px; }
  .trace-step {
    background: #151929; border: 1px solid var(--border); border-radius: 8px; padding: 10px;
  }
  .trace-title { font-size: 12px; color: var(--amber); font-family: Consolas, monospace; margin-bottom: 6px; }
  .bar-row {
    display: grid; grid-template-columns: 115px 1fr 78px; gap: 8px; align-items: center;
    font-family: Consolas, monospace; font-size: 12px; margin: 3px 0;
  }
  .bar-bg { height: 10px; background: #232842; border-radius: 5px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #a78bfa); border-radius: 5px; }
  .vocab-box {
    margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border);
  }
  .vocab-chips { display: flex; flex-wrap: wrap; gap: 5px; max-height: 120px; overflow-y: auto; }
  .vchip {
    font-size: 11px; padding: 3px 7px; border-radius: 6px;
    background: #111420; border: 1px solid #262c44; color: #9aa5ce;
    font-family: Consolas, monospace; cursor: pointer;
  }
  .vchip:hover { border-color: var(--accent); color: #fff; }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>🤖 Mini-PaliGemma + π0.5 左大脑 · 交互拷问台</h1>
    <span class="badge" id="deviceBadge">Loading...</span>
  </header>

  <div class="grid">
    <!-- 左栏：实时环境与遥控 -->
    <div class="card">
      <h2>桌面环境（64×64 实时画面）</h2>
      <div class="scene-wrap">
        <img id="sceneImg" alt="scene" />
        <div class="legend">
          <span><i class="dot" style="background:#00e5ff"></i>青框 = 模型预测 BBox</span>
          <span><i class="dot" style="background:#22c55e"></i>绿框 = 真值参考</span>
        </div>
        <div class="status-box" id="statusBox">加载中...</div>

        <div class="row" style="width:100%">
          <button class="primary" style="flex:1" onclick="autoStep()">🤖 让模型自己走 1 步</button>
          <button onclick="resetEnv()">🎲 换一局</button>
        </div>

        <div style="width:100%; font-size:12px; color:var(--muted); margin-top:4px;">🕹️ 手动捣乱 / 遥控机械爪：</div>
        <div class="controls">
          <div></div>
          <button onclick="manualStep('<act_up>')">⬆ 上</button>
          <div></div>
          <button onclick="manualStep('<act_left>')">⬅ 左</button>
          <button onclick="manualStep('<act_down>')">⬇ 下</button>
          <button onclick="manualStep('<act_right>')">➡ 右</button>
          <button class="green" onclick="manualStep('<act_close>')">✊ 闭合抓取</button>
          <button onclick="manualStep('<act_open>')">🖐 张开放下</button>
          <button onclick="askCurrentLL()">🎯 问下一步</button>
        </div>
      </div>
    </div>

    <!-- 右栏：向模型提问 & 概率透视 -->
    <div class="card">
      <h2>向你的 1.65M 模型提问（Prompt）</h2>
      <div class="prompt-input-row">
        <input id="promptInput" type="text" placeholder="输入词表里的词，例如: qa where is the apple" onkeydown="if(event.key==='Enter') askPrompt()" />
        <button class="primary" onclick="askPrompt()">提问 ▶</button>
      </div>

      <div class="preset-group">
        <div class="preset-label">① WD 图文问答（试试看它真看懂图了吗）</div>
        <div class="row">
          <button class="pill" onclick="quickAsk('qa what color is the distractor')">干扰物啥颜色？</button>
          <button class="pill" onclick="quickAsk('qa is gripper holding apple')">抓到苹果了吗？</button>
          <button class="pill" onclick="quickAsk('qa where is the apple')">苹果在左还是右？</button>
          <button class="pill" onclick="quickAsk('qa where is the bowl')">碗在左还是右？</button>
        </div>
      </div>

      <div class="preset-group">
        <div class="preset-label">② BBox 目标检测（会在左图直接画出青色检测框！）</div>
        <div class="row">
          <button class="pill" onclick="quickAsk('detect apple')">detect apple</button>
          <button class="pill" onclick="quickAsk('detect bowl')">detect bowl</button>
          <button class="pill" onclick="quickAsk('detect distractor')">detect distractor</button>
        </div>
      </div>

      <div class="preset-group">
        <div class="preset-label">③ HL 高层规划 & LL 底层动作（也可以试探“没见过的怪问题”！）</div>
        <div class="row">
          <button class="pill" onclick="quickAsk('hl clean table')">hl clean table</button>
          <button class="pill" onclick="askCurrentLL()">自动填当前 state 问 LL</button>
          <button class="pill" onclick="quickAsk('qa where is the distractor')">🧪 分布外怪题: 干扰物在哪？</button>
          <button class="pill" onclick="quickAsk('detect gripper')">🧪 分布外怪题: detect gripper</button>
        </div>
      </div>

      <div id="errorBox" class="error-box"></div>

      <div class="answer-card">
        <div class="answer-meta" id="askedPrompt">点击上方任意按钮，或自己输入 Prompt 回车提问</div>
        <div class="answer-main" id="modelPred">—</div>
        <div class="answer-meta" id="gtHint"></div>
      </div>

      <div class="trace-wrap" id="traceWrap"></div>

      <div class="vocab-box">
        <div class="preset-label">📖 模型认识的全部 61 个词表 Token（点击可直接追加到输入框）：</div>
        <div class="vocab-chips" id="vocabChips"></div>
      </div>
    </div>
  </div>
</div>

<script>
let currentLLPrompt = "";

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {})
  });
  return await res.json();
}

function updateUI(data) {
  if (data.image) document.getElementById("sceneImg").src = data.image;
  if (data.device) document.getElementById("deviceBadge").textContent = "Device: " + data.device.toUpperCase() + " | 1.652M Params";
  if (data.ll_default_prompt) currentLLPrompt = data.ll_default_prompt;

  if (data.snapshot) {
    const s = data.snapshot;
    document.getElementById("statusBox").innerHTML =
      `Seed: <b>${data.seed}</b> | Step: <b>${data.step}</b> | 状态: <b style="color:${data.done ? '#34d399' : '#fbbf24'}">${data.done ? 'SUCCESS! 🍎✅' : '进行中'}</b><br>` +
      `State: <code>${data.state_text}</code><br>` +
      `苹果: (${s.apple[0]}, ${s.apple[1]}) | 碗: (${s.bowl[0]}, ${s.bowl[1]}) | 干扰物: ${s.distractor[2]}<br>` +
      `专家参考: HL=<code>${data.gt_hl}</code> | LL=<code>${data.gt_ll}</code>`;
  }

  const errBox = document.getElementById("errorBox");
  if (data.error) {
    errBox.style.display = "block";
    errBox.textContent = "⚠️ " + data.error;
  } else {
    errBox.style.display = "none";
  }

  if (data.pred !== undefined) {
    document.getElementById("askedPrompt").textContent = "Prefix: " + (data.prompt || "");
    document.getElementById("modelPred").textContent = data.pred;
    document.getElementById("gtHint").textContent = data.gt_hint ? ("标准答案参考: " + data.gt_hint) : "（分布外自定义问题，无预设标准答案）";
  }

  const traceWrap = document.getElementById("traceWrap");
  if (data.trace && data.trace.length > 0) {
    traceWrap.innerHTML = data.trace.map(st => {
      const bars = st.candidates.map(c => {
        const pct = (c.prob * 100).toFixed(1);
        return `
          <div class="bar-row">
            <span>${escapeHtml(c.token)}</span>
            <div class="bar-bg"><div class="bar-fill" style="width:${Math.max(1, c.prob * 100)}%"></div></div>
            <span>${pct}% (${c.logit})</span>
          </div>`;
      }).join("");
      return `
        <div class="trace-step">
          <div class="trace-title">第 ${st.step} 步吐词 → 选中: ${escapeHtml(st.chosen)} （logits → Softmax Top-5 概率）</div>
          ${bars}
        </div>`;
    }).join("");
  }

  const chips = document.getElementById("vocabChips");
  if (data.vocab && chips.children.length === 0) {
    data.vocab.forEach(tok => {
      if (["<pad>", "<bos>", "<eos>", "<sep>"].includes(tok)) return;
      const el = document.createElement("span");
      el.className = "vchip";
      el.textContent = tok;
      el.onclick = () => {
        const inp = document.getElementById("promptInput");
        inp.value = (inp.value.trim() ? inp.value.trim() + " " : "") + tok;
        inp.focus();
      };
      chips.appendChild(el);
    });
  }
}

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

async function init() {
  const res = await fetch("/api/state");
  updateUI(await res.json());
}
async function resetEnv() {
  updateUI(await postJSON("/api/reset", {}));
}
async function manualStep(action) {
  updateUI(await postJSON("/api/manual_step", { action }));
}
async function autoStep() {
  updateUI(await postJSON("/api/auto_step", {}));
}
async function askPrompt() {
  const prompt = document.getElementById("promptInput").value;
  updateUI(await postJSON("/api/ask", { prompt }));
}
function quickAsk(prompt) {
  document.getElementById("promptInput").value = prompt;
  askPrompt();
}
function askCurrentLL() {
  quickAsk(currentLLPrompt);
}

init();
</script>
</body>
</html>
"""


def make_handler(state: PlaygroundState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass  # 保持终端干净

        def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/state":
                with state.lock:
                    self._send_json(state.snapshot_payload())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8")) if raw else {}

            if self.path == "/api/reset":
                self._send_json(state.reset(body.get("seed")))
            elif self.path == "/api/ask":
                self._send_json(state.ask(body.get("prompt", "")))
            elif self.path == "/api/manual_step":
                self._send_json(state.manual_step(body.get("action", "")))
            elif self.path == "/api/auto_step":
                self._send_json(state.auto_step())
            else:
                self.send_error(404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini-PaliGemma 交互式拷问台")
    parser.add_argument("--ckpt", type=str, default="checkpoints/mini_paligemma.pt")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到模型权重: {ckpt_path.resolve()}，请先运行 train.py！")

    state = PlaygroundState(str(ckpt_path))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    url = f"http://127.0.0.1:{args.port}"
    print(f"[OK] Mini-PaliGemma 交互拷问台已启动: {url}")
    print("[INFO] 按 Ctrl+C 停止服务")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] 已关闭拷问台。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
