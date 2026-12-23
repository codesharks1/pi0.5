"""Stage 2.5 (L2 去脚手架实战)：亲手写完整训练外循环、无 Flow Matching 基线与两阶段闭环推理。

本文件不破坏已跑通的 stage2_train.py / stage2_rollout.py，而是把之前替你代劳的 4 个关键外循环挖空：
  - TODO A1: compute_mse_action_loss      —— 不使用 Flow Matching，直接用 MSE 回归连续动作块（对照基线）
  - TODO A2: train_one_epoch              —— PyTorch 完整训练外循环（支持 fm / mse 两种模式切换）
  - TODO B1: my_generate_subtask          —— 左侧 VLM 自回归逐词解码外循环（大脑吐子任务）
  - TODO B2: my_run_closed_loop_episode   —— π0.5 两阶段滚动闭环控制外循环（大脑+小脑串联执行）

验收方式：
  1. 跑单元测试（8 项全绿才算过关）：
     & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\test_stage2_loops.py
  2. 用你自己写的外循环真正训模型 + 闭环评测（对比 Flow Matching vs 直接 MSE）：
     & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\stage2_ex_loops.py --mode mse --epochs 40
     & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\stage2_ex_loops.py --mode fm  --epochs 40
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from model import compute_vlm_loss
from stage2_env import ContinuousDesktopEnv
from stage2_pi05 import (
    MiniPi05,
    MiniPi05Config,
    compute_pi05_loss,
    sample_actions_flow_matching,
)
from stage2_rollout import make_trajectory_frame
from stage2_train import try_load_stage1_weights
from tokenizer import MiniTokenizer


# ============================================================================
# 关卡 A：训练外循环 + 无 Flow Matching (Direct MSE) 对照基线
# ============================================================================


def compute_mse_action_loss(
    model: MiniPi05,
    images: torch.Tensor,
    input_ids: torch.Tensor,
    text_prefix_lens: torch.Tensor,
    gt_actions: torch.Tensor,
    alpha: float = 2.0,
    pad_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ====================================================================
    TODO A1: 无 Flow Matching 基线 —— 一步直接 MSE 回归连续动作块
    ====================================================================
    背景：
      为了对比验证 Flow Matching 到底带来了什么变化，我们复用同一个 MiniPi05 双专家网络，
      但【去掉加噪插值、去掉速度场、去掉随机 τ】，直接让右脑一步吐出预测动作块 pred_actions！

    输入:
      model:            MiniPi05 模型
      images:           (B, 3, 64, 64)
      input_ids:        (B, L_txt)
      text_prefix_lens: (B,)
      gt_actions:       (B, H, d) 专家真实动作块
      alpha:            float，右侧动作 MSE Loss 的权重
      pad_id:           int，padding token id

    分步提示（你目前水平适中，给你清晰路标，自己敲代码）：
      1. 构造「纯零占位动作输入」zero_actions：形状与 gt_actions 一致 (B, H, d)，全 0，
         同 device / dtype（可用 torch.zeros_like）；
      2. 构造「固定时间步」zero_tau：形状 (B, 1, 1)，全 0.0，float32，与 images 同 device；
         （相当于告诉右脑：不用管时间进度，直接看左脑图像和子任务把最终动作吐出来！）
      3. 调用一次 model(images, input_ids, text_prefix_lens, noisy_actions=zero_actions, tau=zero_tau)
         拿到 (vlm_logits, pred_actions)；
      4. 分别计算：
         - ce_loss  = compute_vlm_loss(vlm_logits, input_ids, model.cfg.num_vis_tokens, text_prefix_lens, pad_id=pad_id)
         - act_loss = F.mse_loss(pred_actions, gt_actions)
         - total_loss = ce_loss + alpha * act_loss

    返回:
      (total_loss, ce_loss, act_loss) 三个标量张量（注意顺序别又写反啦哈哈！）。
    """
    zero_action = torch.zeros_like(gt_actions, device=images.device, dtype=torch.float32)
    zero_tau = torch.full((images.shape[0], 1, 1), 0.0, device=images.device, dtype=torch.float)
    vlm_logits, pred_action = model(images, input_ids, text_prefix_lens, noisy_actions=zero_action, tau=zero_tau)
    ce_loss = compute_vlm_loss(vlm_logits, input_ids, model.cfg.num_vis_tokens, text_prefix_lens, pad_id=pad_id)
    act_loss = F.mse_loss(pred_action, gt_actions)
    total_loss = ce_loss + alpha * act_loss
    return (total_loss, ce_loss, act_loss)


def train_one_epoch(
    model: MiniPi05,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pad_id: int = 0,
    alpha: float = 2.0,
    mode: str = "fm",
    max_grad_norm: float = 1.0,
) -> Tuple[float, float]:
    """
    ====================================================================
    TODO A2: 亲手写 PyTorch 核心训练外循环（单 Epoch）
    ====================================================================
    输入:
      model:         MiniPi05 模型
      train_loader:  DataLoader，每个 batch 解包出 (imgs, ids, p_lens, acts) 四个张量
      optimizer:     PyTorch 优化器（如 AdamW）
      device:        目标计算设备（cuda 或 cpu）
      pad_id:        int
      alpha:         float，右侧动作 Loss 权重
      mode:          "fm"（Flow Matching 模式）或 "mse"（无 Flow Matching 直接回归模式）
      max_grad_norm: float，梯度裁剪上限（防梯度爆炸）

    分步提示（标准 PyTorch 训练五步曲，务必背进肌肉记忆）：
      1. 进入训练模式：model.train()
      2. 准备累计变量：total_ce = 0.0, total_act = 0.0, num_batches = 0
      3. 遍历 for imgs, ids, p_lens, acts in train_loader:
         a) 把这 4 个张量全部搬到 device（.to(device)）
         b) 清空上一步残留梯度：optimizer.zero_grad()（千万别漏，否则梯度会越加越炸！）
         c) 根据 mode 计算三元组 (total_loss, ce_loss, act_loss)：
            - 若 mode == "fm"：调 compute_pi05_loss(...)
            - 若 mode == "mse"：调你刚写的 compute_mse_action_loss(...)
            - 其他非法 mode：raise ValueError(f"未知 mode: {mode}")
         d) 反向传播算梯度：total_loss.backward()
         e) 梯度裁剪：torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
         f) 更新模型参数：optimizer.step()
         g) 累加标量日志（用 .item() 转成普通 Python float，防止把计算图留在显存里 OOM！）：
            total_ce += float(ce_loss.item())
            total_act += float(act_loss.item())
            num_batches += 1
      4. 返回本轮平均的 (avg_ce, avg_act)（注意防除零：max(1, num_batches)）。

    返回:
      (avg_ce_loss, avg_act_loss): Tuple[float, float]
    """
    model.train()
    total_ce, total_act, num_batches = 0.0, 0.0, 0
    for imgs, ids, p_lens, acts in train_loader:
        imgs, ids, p_lens, acts = (t.to(device) for t in (imgs, ids, p_lens, acts))
        optimizer.zero_grad(set_to_none=True)
        if mode == "fm":
            total_loss, ce_loss, act_loss = compute_pi05_loss(model, imgs, ids, p_lens, acts, alpha, pad_id)
        elif mode == "mse":
            total_loss, ce_loss, act_loss = compute_mse_action_loss(model, imgs, ids, p_lens, acts, alpha, pad_id)
        else:
            raise ValueError(f"未知的mode: {mode}")
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_ce += float(ce_loss.item())
        total_act += float(act_loss.item())
        num_batches += 1
    num_batches = max(1, num_batches)
    return (total_ce/num_batches, total_act/num_batches)           

# ============================================================================
# 关卡 B：两阶段分层推理外循环（左侧自回归大脑 + 右侧闭环滚动小脑）
# ============================================================================


@torch.no_grad()
def my_generate_subtask(
    model: MiniPi05,
    image: torch.Tensor,
    prefix_ids: List[int],
    eos_id: int,
    max_new_tokens: int = 6,
) -> List[int]:
    """
    ====================================================================
    TODO B1: 亲手写左侧 VLM 自回归逐词解码外循环（贪心解码）
    ====================================================================
    背景：
      推理第 1 阶段只用【左侧大脑】，一个词一个词往外吐子任务（比如 "subtask" -> "pick" -> "apple" -> <eos>）。
      这一步右侧 Action Expert 不工作，所以传给 model 的 noisy_actions=None, tau=None！

    输入:
      model:          MiniPi05 模型
      image:          (3, 64, 64) 或 (1, 3, 64, 64) 单张当前画面张量
      prefix_ids:     List[int]，已编码好的前缀 token id 列表（末尾已包含 <sep>）
      eos_id:         int，结束符 <eos> 的 token id
      max_new_tokens: int，最多生成多少个新 token（防死循环）

    分步提示：
      1. 切到评估模式：model.eval()
      2. 获取模型所在设备：device = next(model.parameters()).device
      3. 确保图像是 4 维 (1, 3, 64, 64) 且在 device 上：
         若 image.dim() == 3，用 image.unsqueeze(0).to(device)，否则 image.to(device)
      4. 复制一份输入序列列表 cur_ids = list(prefix_ids)（别原地改坏调用方的 list！）
      5. 固定前缀长度张量 p_len = torch.tensor([len(prefix_ids)], dtype=torch.long, device=device)
         ⚠️ 思考一下：为什么循环里每多吐出一个词，p_len 却【始终保持不变】？
            （因为 Prefix 是 A 段，新吐出来的子任务词属于 B 段 Suffix！）
      6. 准备结果列表 generated: List[int] = []，循环最多 max_new_tokens 次：
         a) 把当前序列 cur_ids 转成形状 (1, len(cur_ids)) 的 long 张量 ids_t（放到 device）
         b) 调 logits, _ = model(img, ids_t, p_len, noisy_actions=None, tau=None)
            -> logits 形状是 (1, N_vis + len(cur_ids), vocab_size)
         c) 取序列【最后一个位置】的预测分布 logits[0, -1]，用 .argmax(dim=-1).item() 拿到 int 型的 next_id
         d) 若 next_id == eos_id：立刻 break（不要把 eos_id 塞进 generated！）
         e) 否则：把 next_id 同时追加到 generated 和 cur_ids 末尾，继续下一轮循环！
      7. 返回 generated（不包含 <eos>）。

    返回:
      generated: List[int]
    """
    model.eval()
    device = next(model.parameters()).device
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.to(device)
    cur_ids = list(prefix_ids)
    p_len = torch.tensor([len(prefix_ids)], device=device, dtype=torch.long)
    generated: List[int] = []
    # ids_t的大小是[1, prefix_ids]
    ids_t = torch.tensor(cur_ids, device=device, dtype=torch.long).unsqueeze(0)
    for _ in range(max_new_tokens):  
      logits, _ = model(image, ids_t, p_len)
      # next_id直接就是一个数字
      next_id = logits[0,-1,:].argmax(dim=-1).item()
      if next_id != eos_id:
          generated.append(next_id)
          t = torch.tensor([next_id], device=device, dtype=torch.long).unsqueeze(0)
          ids_t = torch.cat([ids_t, t], dim=-1)
      else:
          break
    return generated
@torch.no_grad()
def my_run_closed_loop_episode(
    model: MiniPi05,
    tok: MiniTokenizer,
    device: torch.device,
    seed: int,
    mode: str = "fm",
    exec_horizon: int = 4,
    num_denoise_steps: int = 10,
    max_steps: int = 44,
    record: bool = False,
) -> Tuple[bool, int, List[Image.Image]]:
    """
    ====================================================================
    TODO B2: 亲手写 π0.5 两阶段滚动闭环推理外循环（Receding Horizon）
    ====================================================================
    背景：
      把「看图 → 大脑吐子任务 → 小脑预测未来 8 步动作块 → 执行前 exec_horizon 步 → 重新看图」
      串成一个完整的真实机器人控制闭环！

    输入:
      model:             MiniPi05 模型
      tok:               MiniTokenizer
      device:            设备
      seed:              int，环境随机种子
      mode:              "fm"（10 步 Flow Matching 去噪）或 "mse"（1 步直接前向回归）
      exec_horizon:      int，每次预测 8 步动作块后，实际只执行前几步再重新看图规划（默认 4）
      num_denoise_steps: int，Flow Matching 去噪步数（默认 10）
      max_steps:         int，一局最多允许走多少步（默认 44）
      record:            bool，是否顺手录帧用于保存 GIF

    分步提示：
      1. 切到评估模式 model.eval()；初始化环境 env = ContinuousDesktopEnv(seed=seed)
         准备 frames: List[Image.Image] = []，step_count = 0，
         合法子任务集合 valid_subtasks = {"subtask pick apple", "subtask place apple in bowl", "subtask done"}
      2. 外层规划循环 while step_count < max_steps:
         [第 1 阶段：左脑看图拆子任务]
         a) 取当前画面并转成 (1, 3, 64, 64) tensor：
            img_t = torch.from_numpy(env.render_chw_float()).unsqueeze(0).to(device)
         b) 构造高层指令+状态前缀：prefix_str = f"hl clean table {env.get_state_text()}"
            编码为前缀 id 列表：prefix_ids = tok.encode_prefix_for_infer(prefix_str)
         c) 调用你刚写的 my_generate_subtask(model, img_t, prefix_ids, eos_id=tok.eos_id, max_new_tokens=6)
            解码成字符串 subtask_str = tok.decode(subtask_ids)
            兜底防乱码：safe_subtask = subtask_str if subtask_str in valid_subtasks else "subtask pick apple"

         [第 2 阶段：把子任务接回序列，右脑输出未来 (H=8, 3) 连续动作块 pred_chunk]
         d) 打包完整序列：full_ids, p_len = tok.encode_pair(prefix_str, safe_subtask, max_text_len=24)
            转张量：ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
                   p_len_t = torch.tensor([p_len], dtype=torch.long, device=device)
         e) 按 mode 拿到形状 (H, 3) 的 numpy 数组 pred_chunk：
            - 若 mode == "fm"：调 sample_actions_flow_matching(model, img_t, ids_t, p_len_t, num_steps=num_denoise_steps)
              取第 0 条样本转 numpy：[0].cpu().numpy()
            - 若 mode == "mse"：构造全 0 占位动作 (1, chunk_size, action_dim) 与全 0 tau (1, 1, 1)，
              调 _, pred_a = model(img_t, ids_t, p_len_t, noisy_actions=..., tau=...)
              取 [0].cpu().numpy()
            - 其他非法 mode：raise ValueError(f"未知 mode: {mode}")

         [第 3 阶段：滚动执行前 exec_horizon 步]
         f) 内层循环 for k in range(exec_horizon):
            - 若 record 为 True：frames.append(make_trajectory_frame(env, step_count, safe_subtask, pred_chunk[k:]))
            - 执行一步环境：_, done = env.step(pred_chunk[k])
            - step_count += 1
            - 若 done 为 True：
                若 record 为 True，再补一帧成功画面（可参考 stage2_rollout.py 第 106 行）
                立刻 return (True, step_count, frames)
            - 若 step_count >= max_steps：break
      3. 如果超过 max_steps 仍未完成，return (False, step_count, frames)

    返回:
      (success, step_count, frames): Tuple[bool, int, List[Image.Image]]
    """
    model.eval()
    env = ContinuousDesktopEnv(seed=seed)
    frames : List[Image.Image] = []
    step_count = 0
    while(step_count < max_steps):
      # 大小是(1,3,64,64)
      image_t = torch.from_numpy(env.render_chw_float()).unsqueeze(0).to(device)
      # 构建prefix prefix包括上层指令+机器人的state
      prefix_str = f"hl clean table {env.get_state_text()}"
      # encode成id
      prefix_ids = tok.encode_prefix_for_infer(prefix_str)
      # 先走一边模型,生成子任务
      sub_task_ids = my_generate_subtask(model, image_t, prefix_ids, eos_id=tok.eos_id, max_new_tokens=6)
      subtask_str = tok.decode(sub_task_ids)
      # full_ids是prefix+suffix的总大小,p_len是prefix的大小
      full_ids, p_len = tok.encode_pair(prefix_str, subtask_str, max_text_len= 24)
      ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
      p_len_t = torch.tensor([p_len], dtype=torch.long, device=device)
      if mode == "fm":
          # action的大小是(B,H,d)
          pred_chunk = sample_actions_flow_matching(model, image_t, ids_t, p_len_t, num_steps=num_denoise_steps)
          pred_chunk = pred_chunk.detach().cpu().numpy()[0]
      elif mode == "mse":
          action = torch.full((1, model.cfg.chunk_size, model.cfg.action_dim), 0.0, device=device, dtype=torch.float32)
          tau = torch.full((1, 1, 1), 0.0, device=device, dtype=torch.float32)
          _, pred_chunk = model(image_t, ids_t, p_len_t, noisy_actions=action, tau=tau)
          pred_chunk = pred_chunk.detach().cpu().numpy()[0]
      else:
          raise ValueError(f"未知 mode: {mode}")  
      for k in range(exec_horizon):
          if record:
              frames.append(make_trajectory_frame(env, step_count, subtask_str, pred_chunk[k:]))
          _, done = env.step(pred_chunk[k])
          step_count += 1
          if done:
              if record:
                  frames.append(
                        make_trajectory_frame(
                        env, step_count, "subtask done", np.zeros((1, 3)), status=f"SUCCESS!{mode}"
                        )
                              )
              return (True, step_count, frames)
          if step_count >= max_steps:
              break
    return (False, step_count, frames)
# ============================================================================
# CLI 入口（搬砖层：串起你亲手写的 TODO A1/A2/B1/B2 直接开训+评测）
# ============================================================================


@torch.no_grad()
def quick_eval(
    model: MiniPi05,
    val_loader: DataLoader,
    device: torch.device,
    pad_id: int,
    alpha: float,
    mode: str,
) -> Tuple[float, float, float]:
    model.eval()
    tot_ce, tot_act, n_b = 0.0, 0.0, 0
    mae, mae_b = 0.0, 0
    for i, (imgs, ids, p_lens, acts) in enumerate(val_loader):
        imgs, ids, p_lens, acts = imgs.to(device), ids.to(device), p_lens.to(device), acts.to(device)
        if mode == "fm":
            _, ce, act = compute_pi05_loss(model, imgs, ids, p_lens, acts, alpha=alpha, pad_id=pad_id)
        else:
            _, ce, act = compute_mse_action_loss(model, imgs, ids, p_lens, acts, alpha=alpha, pad_id=pad_id)
        tot_ce += float(ce.item())
        tot_act += float(act.item())
        n_b += 1
        if i < 2:
            if mode == "fm":
                pred = sample_actions_flow_matching(model, imgs, ids, p_lens, num_steps=10)
            else:
                z_a = torch.zeros_like(acts)
                z_t = torch.zeros((imgs.shape[0], 1, 1), device=device, dtype=torch.float32)
                _, pred = model(imgs, ids, p_lens, noisy_actions=z_a, tau=z_t)
            mae += float((pred - acts).abs().mean().item())
            mae_b += 1
    return tot_ce / max(1, n_b), tot_act / max(1, n_b), mae / max(1, mae_b)


def main() -> None:
    parser = argparse.ArgumentParser(description="用你亲手写的外循环训练并评测 Mini-π0.5 (FM vs Direct MSE)")
    parser.add_argument("--mode", type=str, choices=["fm", "mse"], default="fm")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--init-stage1", type=str, default="")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device={device} | Mode={args.mode.upper()} | Epochs={args.epochs}")

    data_dir = Path(args.data_dir)
    train_d = torch.load(data_dir / "stage2_train.pt", weights_only=True)
    val_d = torch.load(data_dir / "stage2_val.pt", weights_only=True)
    train_loader = DataLoader(
        TensorDataset(train_d["images"], train_d["input_ids"], train_d["text_prefix_lens"], train_d["actions"]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_d["images"], val_d["input_ids"], val_d["text_prefix_lens"], val_d["actions"]),
        batch_size=args.batch_size,
        shuffle=False,
    )

    tok = MiniTokenizer()
    cfg = MiniPi05Config(vocab_size=tok.vocab_size, pad_id=tok.pad_id)
    model = MiniPi05(cfg).to(device)
    if args.init_stage1:
        try_load_stage1_weights(model, args.init_stage1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_ce, tr_act = train_one_epoch(
            model, train_loader, optimizer, device, pad_id=tok.pad_id, alpha=args.alpha, mode=args.mode
        )
        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            v_ce, v_act, v_mae = quick_eval(model, val_loader, device, tok.pad_id, args.alpha, args.mode)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | tr_ce={tr_ce:.4f} tr_{args.mode}={tr_act:.4f} | "
                f"val_ce={v_ce:.4f} val_{args.mode}={v_act:.4f} | MAE={v_mae:.4f} | {time.time()-t0:.1f}s"
            )

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"stage2_my_{args.mode}.pt"
    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_path)
    print(f"[OK] 权重已保存至: {ckpt_path.resolve()}")

    # 用你亲手写的闭环外循环评测
    ok_cnt = 0
    saved_frames: List[Image.Image] = []
    for i in range(args.eval_episodes):
        ok, _, frames = my_run_closed_loop_episode(
            model, tok, device, seed=3000 + i, mode=args.mode, record=(not saved_frames)
        )
        if ok:
            ok_cnt += 1
            if not saved_frames and frames:
                saved_frames = frames
    print(f"=== [{args.mode.upper()}] 自写外循环闭环成功率: {ok_cnt}/{args.eval_episodes} ({ok_cnt/args.eval_episodes*100:.1f}%) ===")
    if saved_frames:
        gif_path = Path("outputs") / f"stage2_my_{args.mode}.gif"
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        saved_frames[0].save(gif_path, save_all=True, append_images=saved_frames[1:], duration=180, loop=0)
        print(f"[OK] 闭环 GIF 已导出: {gif_path.resolve()}")


if __name__ == "__main__":
    main()
