"""Stage 2: 缩微版 π0 / π0.5 完整架构（左侧 VLM + 右侧 Action Expert + Flow Matching）。

【渐进式教练模式 · 升级版（已按约定削减一半提示）】
你已经通关 Stage 1（Patchify / Prefix-Suffix Mask / Cross-Entropy），所以本文件复用你写好的
`MiniSigLIP` 与 `compute_vlm_loss`，并把 π0 与 π0.5 新增的 **4 个核心机制** 留空给你亲手实现：

  TODO 1: build_pi05_joint_attention_mask
          3 段块状协同掩码 [Prefix(A) | Suffix(B) | Action Chunk(C)]
  TODO 2: JointExpertBlock.forward
          左右双专家权重分流 ρ(x) + 逐层拼接 Q/K/V 联合注意力（非对称宽度 128 vs 64）
  TODO 3: compute_pi05_loss
          Flow Matching 加噪插值 + 速度场目标 (ω - a) + π0.5 公式 (1) 双 Loss
  TODO 4: sample_actions_flow_matching
          推理时 10 步 Euler 去噪积分（注意符号方向，反了单测立刻抓包！）

每完成一处，跑 `python test_stage2.py` 验收（共 9 项严苛单测）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# 复用你 Stage 1 已经写好并通过审稿的模块！
from model import MiniPaliGemmaConfig, MiniSigLIP, RMSNorm, SwiGLUMLP, compute_vlm_loss


@dataclass
class MiniPi05Config:
    # 左侧 VLM 参数（与 Stage 1 完全对齐，支持直接加载 Stage 1 预训练权重）
    img_size: int = 64
    patch_size: int = 8
    d_vlm: int = 128
    # 右侧 Action Expert 参数（更瘦：64 维，但注意力头数与 head_dim 与左侧严格对齐！）
    d_act: int = 64
    n_heads: int = 4
    head_dim: int = 32  # attn_dim = n_heads * head_dim = 128
    vision_layers: int = 2
    num_layers: int = 4  # 左右双专家层数必须相同，逐层牵手！
    ffn_mult: int = 4
    max_vlm_seq_len: int = 96
    vocab_size: int = 64
    pad_id: int = 0
    # 连续动作块参数
    action_dim: int = 3
    chunk_size: int = 8

    @property
    def num_vis_tokens(self) -> int:
        grid = self.img_size // self.patch_size
        return grid * grid

    @property
    def attn_dim(self) -> int:
        return self.n_heads * self.head_dim


class SinusoidalTimeEmbed(nn.Module):
    """正弦时间步编码：将标量 τ ∈ [0, 1] 映射为 d_act 维向量（搬砖层：已实现）。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        """tau: (B,) 或 (B, 1) 或 (B, 1, 1) -> 输出 (B, 1, dim)。"""
        t = tau.reshape(-1).float()  # (B,)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t[:, None] * freqs[None, :] * 100.0  # (B, half)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)
        return self.mlp(emb).unsqueeze(1)  # (B, 1, dim)


class ActionInputEncoder(nn.Module):
    """将加噪动作块 (B, H, action_dim) + 时间步 τ 编码为 Action Expert 输入 (B, H, d_act)（搬砖层：已实现）。"""

    def __init__(self, cfg: MiniPi05Config) -> None:
        super().__init__()
        self.in_proj = nn.Linear(cfg.action_dim, cfg.d_act)
        self.time_embed = SinusoidalTimeEmbed(cfg.d_act)
        self.act_pos_embed = nn.Parameter(torch.randn(1, cfg.chunk_size, cfg.d_act) * 0.02)
        self.fuse = nn.Sequential(
            nn.Linear(cfg.d_act, cfg.d_act),
            nn.SiLU(),
            nn.Linear(cfg.d_act, cfg.d_act),
        )

    def forward(self, noisy_actions: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        # noisy_actions: (B, H, action_dim), tau: (B, 1, 1)
        H = noisy_actions.shape[1]
        h = self.in_proj(noisy_actions) + self.time_embed(tau) + self.act_pos_embed[:, :H, :]
        return self.fuse(h)  # (B, H, d_act)


def build_pi05_joint_attention_mask(
    prefix_lens: torch.Tensor,
    vlm_len: int,
    act_len: int,
    vlm_pad_mask: torch.Tensor,
) -> torch.Tensor:
    """
    ====================================================================
    TODO 1: 构造 π0.5 三段块状协同 Attention Mask
    ====================================================================
    完整序列由 3 段拼成，总长度 T = vlm_len + act_len：
      - Segment A (Prefix):  下标 [0, prefix_lens[b])       — 图像 + 大指令 + State + <sep>
      - Segment B (Suffix):  下标 [prefix_lens[b], vlm_len) — 子任务文本 (+ <eos> + 可能的 <pad>)
      - Segment C (Actions): 下标 [vlm_len, T)              — H 个加噪连续动作 Token（永不为 pad）

    输入:
      prefix_lens:  (B,) long，已包含 N_vis 的总 Prefix 长度
      vlm_len:      int，左侧 VLM 序列总长 (N_vis + L_txt)
      act_len:      int，右侧连续动作块长度 H
      vlm_pad_mask: (B, vlm_len) bool，True 表示该位置是 <pad>

    可见性规则（mask[b, 0, i, j] == True 当且仅当）：
      1. Key j 有效（若 j < vlm_len 则 ~vlm_pad_mask[b, j]；若 j >= vlm_len 恒有效）；
      2. 按 Query i 所在段：
         - i 在 A 内：只能看 A（全双向），严禁看 B 和 C；
         - i 在 B 内：看全 A + 自己在 B 内因果（j <= i），严禁看 C；
         - i 在 C 内：看全 A + 所有有效 B + 自己在 C 内全双向（论文原话：continuous action tokens use bidirectional attention）。

    返回:
      attn_mask: (B, 1, T, T) bool，设备与输入一致。
    """
    T = vlm_len + act_len
    B = prefix_lens.shape[0]
    # 依旧倒三角
    attn_mask = torch.tril(torch.ones((T, T), device = prefix_lens.device, dtype=torch.bool))
    # 复制B个批次当前形状变成[B,T,T]
    attn_mask = attn_mask.unsqueeze(0).repeat(B, 1, 1)
    for b in range(B):
        p = int(prefix_lens[b])
        attn_mask[b,:p,:p] = True
        attn_mask[b,vlm_len:,vlm_len:] = True
    action_pad_mask = torch.zeros((B, act_len), device= prefix_lens.device, dtype=torch.bool)
    vlm_pad_mask = torch.cat([vlm_pad_mask, action_pad_mask], dim=1)
    vlm_pad_mask = vlm_pad_mask.bool().unsqueeze(1)
    attn_mask = attn_mask & ~vlm_pad_mask
    attn_mask = attn_mask.unsqueeze(1)
    return attn_mask


class JointExpertBlock(nn.Module):
    """π0 / π0.5 单层双专家 Transformer Block（对应论文中的专家分流 ρ(x)）。

    左右两侧各自拥有独立的 Norm / QKV / OutProj / MLP 权重（宽度不同：d_vlm=128 vs d_act=64），
    但两边的 Q, K, V 投影后均对齐到相同的 (n_heads, head_dim)，以便在 Attention 处拼接交互。
    """

    def __init__(self, cfg: MiniPi05Config) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.attn_dim = cfg.attn_dim

        # 左侧 VLM 专家权重 (width = d_vlm)
        self.vlm_norm1 = RMSNorm(cfg.d_vlm)
        self.vlm_qkv = nn.Linear(cfg.d_vlm, 3 * self.attn_dim, bias=False)
        self.vlm_out_proj = nn.Linear(self.attn_dim, cfg.d_vlm, bias=False)
        self.vlm_norm2 = RMSNorm(cfg.d_vlm)
        self.vlm_mlp = SwiGLUMLP(cfg.d_vlm, cfg.ffn_mult)

        # 右侧 Action Expert 权重 (width = d_act，更瘦但 head_dim 与左侧严格一致)
        self.act_norm1 = RMSNorm(cfg.d_act)
        self.act_qkv = nn.Linear(cfg.d_act, 3 * self.attn_dim, bias=False)
        self.act_out_proj = nn.Linear(self.attn_dim, cfg.d_act, bias=False)
        self.act_norm2 = RMSNorm(cfg.d_act)
        self.act_mlp = SwiGLUMLP(cfg.d_act, cfg.ffn_mult)

    def forward(
        self,
        x_vlm: torch.Tensor,
        x_act: torch.Tensor | None,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """
        ====================================================================
        TODO 2: 实现左右双专家逐层协同注意力 + 独立残差/MLP 分流
        ====================================================================
        输入:
          x_vlm:     (B, T_vlm, d_vlm)
          x_act:     (B, H, d_act) 或 None（当仅用左脑生成子任务文本时为 None！）
          attn_mask: (B, 1, T, T) bool，当 x_act 非 None 时 T = T_vlm + H；否则 T = T_vlm

        要求:
          1. 左侧 x_vlm 过 self.vlm_norm1 -> self.vlm_qkv 拆出 (q_v, k_v, v_v)，各为 (B, n_heads, T_vlm, head_dim)
          2. 若 x_act 非 None：
             - 右侧 x_act 过 self.act_norm1 -> self.act_qkv 拆出 (q_a, k_a, v_a)，各为 (B, n_heads, H, head_dim)
             - 沿序列维 (dim=2) 拼接成统一的 (Q, K, V)，形状 (B, n_heads, T_vlm + H, head_dim)
             - 计算一次联合 Scaled Dot-Product Attention（用 attn_mask 屏蔽 False 位置为 -inf，softmax 后 nan_to_num）
             - 把注意力输出合并多头后，沿序列维劈回 out_v (B, T_vlm, attn_dim) 与 out_a (B, H, attn_dim)
             - 各自回流到自己的权重做残差与 MLP：
                 x_vlm = x_vlm + vlm_out_proj(out_v) -> 再加 vlm_mlp(vlm_norm2(x_vlm))
                 x_act = x_act + act_out_proj(out_a) -> 再加 act_mlp(act_norm2(x_act))
          3. 若 x_act 为 None（纯左侧文本推理模式）：
             - 只用左侧的 (q_v, k_v, v_v) 与 attn_mask 做注意力与左侧 MLP，返回 (x_vlm, None)

        返回:
          (x_vlm_out, x_act_out)
        """
        B, T_vlm, d_vlm = x_vlm.shape
        # 当前的形状是(B, T_vlm, 3 * attn_dim) T对应的是Token的数量
        vlm_qkv = self.vlm_qkv(self.vlm_norm1(x_vlm))
        # 当前的形状是(B, T_vlm, attn_dim)
        vlm_qkv = torch.chunk(vlm_qkv, chunks=3, dim=-1)
        # 拆分注意力头
        q_v, k_v, v_v = [t.reshape(B, T_vlm, self.n_heads, self.head_dim).transpose(1, 2)
                         for t in vlm_qkv]
        if x_act is not None:
            _, H, d_act = x_act.shape
            # 当前的大小是(B, H, d_act) H是要动作块的长度 d_act是隐藏的大小
            act_qkv = self.act_qkv(self.act_norm1(x_act))
            act_qkv = torch.chunk(act_qkv, chunks=3, dim=-1)
            q_a, k_a, v_a = [t.reshape(B, H, self.n_heads, self.head_dim).transpose(1, 2)
                         for t in act_qkv]
            # 以下东西的大小都是(B,n_heads,H+T_vlm,head_dim)
            q = torch.cat([q_v, q_a], dim=2)
            k = torch.cat([k_v, k_a], dim=2)
            v = torch.cat([v_v, v_a], dim=2)
        else:
            q, k, v = q_v, k_v, v_v

        scores = torch.matmul(q, k.transpose(-2, -1))/math.sqrt(self.head_dim)
        # 这个函数的用法是把True的位置标记成函数的第二个数值
        scores = scores.masked_fill(~attn_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        # 把nan换成0，防止梯度爆炸
        weights = torch.nan_to_num(weights, nan=0.0)
        # 当前的大小是(B,n_head,H+T_vlm,head_dim)
        out = torch.matmul(weights, v)
        # 回到原来的大小
        # out_v的大小是(B,n_head,T_vlm,head_dim)
        # out_a的大小是(B,n_head,H,head_dim)
        if x_act is not None:
            out_v, out_a = torch.split(out, [T_vlm, H], dim=-2)
            # out_v的大小是(B,T_vlm,attn_dim)
            # out_a的大小是(B,H,attn_dim)
            out_v = out_v.transpose(1,2).reshape(B, T_vlm, self.attn_dim)
            out_a = out_a.transpose(1,2).reshape(B, H, self.attn_dim)
            # 做残差 当前的大小是
            # x_vlm的大小是(B,T_vlm,d_vlm)
            # x_act的大小是(B,H,d_act)
            x_vlm = x_vlm + self.vlm_out_proj(out_v)
            x_act = x_act + self.act_out_proj(out_a)
            # x_vlm的大小是(B,T_vlm,d_vlm)
            # x_act的大小是(B,H,d_act)
            out_vlm = x_vlm + self.vlm_mlp(self.vlm_norm2(x_vlm))
            out_act = x_act + self.act_mlp(self.act_norm2(x_act))
            return out_vlm, out_act
        else:
            out_v = out.transpose(1,2).reshape(B, T_vlm, self.attn_dim)
            x_vlm = x_vlm + self.vlm_out_proj(out_v)
            out_vlm = x_vlm + self.vlm_mlp(self.vlm_norm2(x_vlm))
            return (out_vlm, None)

class MiniPi05(nn.Module):
    """完整缩微版 π0 / π0.5（左 PaliGemma VLM + 右 Flow Matching Action Expert）。"""

    def __init__(self, cfg: MiniPi05Config) -> None:
        super().__init__()
        self.cfg = cfg

        # 复用 Stage 1 的 MiniSigLIP
        vis_cfg = MiniPaliGemmaConfig(
            img_size=cfg.img_size,
            patch_size=cfg.patch_size,
            d_model=cfg.d_vlm,
            n_heads=cfg.n_heads,
            vision_layers=cfg.vision_layers,
            llm_layers=cfg.num_layers,
            ffn_mult=cfg.ffn_mult,
            max_seq_len=cfg.max_vlm_seq_len,
            vocab_size=cfg.vocab_size,
            pad_id=cfg.pad_id,
        )
        self.vision_encoder = MiniSigLIP(vis_cfg)
        self.mm_projector = nn.Linear(cfg.d_vlm, cfg.d_vlm, bias=False)
        self.text_embed = nn.Embedding(cfg.vocab_size, cfg.d_vlm)
        self.vlm_pos_embed = nn.Parameter(torch.randn(1, cfg.max_vlm_seq_len, cfg.d_vlm) * 0.02)

        # 右侧动作编码器
        self.action_in_encoder = ActionInputEncoder(cfg)

        # 4 层左右双专家协同 Block
        self.blocks = nn.ModuleList([JointExpertBlock(cfg) for _ in range(cfg.num_layers)])

        # 左右各自出口层
        self.vlm_norm = RMSNorm(cfg.d_vlm)
        self.lm_head = nn.Linear(cfg.d_vlm, cfg.vocab_size, bias=False)

        self.act_norm = RMSNorm(cfg.d_act)
        self.action_out_proj = nn.Linear(cfg.d_act, cfg.action_dim)

    def encode_vlm_inputs(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        vis = self.mm_projector(self.vision_encoder(images))
        txt = self.text_embed(input_ids)
        x = torch.cat([vis, txt], dim=1)
        return x + self.vlm_pos_embed[:, : x.shape[1], :]

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        text_prefix_lens: torch.Tensor,
        noisy_actions: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """联合前向传播：
        - 若 noisy_actions & tau 提供：走完整左右双专家，返回 (vlm_logits, pred_v)
        - 若 noisy_actions 为 None：仅走左侧 VLM（用于生成高层子任务文本），返回 (vlm_logits, None)
        """
        B, L_txt = input_ids.shape
        N_vis = self.cfg.num_vis_tokens
        vlm_len = N_vis + L_txt

        x_vlm = self.encode_vlm_inputs(images, input_ids)
        vis_pad = torch.zeros((B, N_vis), dtype=torch.bool, device=input_ids.device)
        vlm_pad_mask = torch.cat([vis_pad, input_ids == self.cfg.pad_id], dim=1)
        total_prefix_lens = text_prefix_lens + N_vis

        if noisy_actions is not None:
            assert tau is not None, "提供 noisy_actions 时必须同时提供时间步 tau！"
            act_len = noisy_actions.shape[1]
            x_act = self.action_in_encoder(noisy_actions, tau)
        else:
            act_len = 0
            x_act = None

        attn_mask = build_pi05_joint_attention_mask(
            prefix_lens=total_prefix_lens,
            vlm_len=vlm_len,
            act_len=act_len,
            vlm_pad_mask=vlm_pad_mask,
        )

        for blk in self.blocks:
            x_vlm, x_act = blk(x_vlm, x_act, attn_mask=attn_mask)

        vlm_logits = self.lm_head(self.vlm_norm(x_vlm))
        pred_v = self.action_out_proj(self.act_norm(x_act)) if x_act is not None else None
        return vlm_logits, pred_v

    @torch.no_grad()
    def generate_subtask(
        self,
        image: torch.Tensor,
        prefix_ids: List[int],
        eos_id: int,
        max_new_tokens: int = 6,
    ) -> List[int]:
        """π0.5 推理第 1 步：仅用左侧 VLM 自回归生成高层子任务文本（搬砖层：已实现）。"""
        self.eval()
        device = next(self.parameters()).device
        img = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)
        cur_ids = list(prefix_ids)
        p_len = torch.tensor([len(prefix_ids)], dtype=torch.long, device=device)

        generated: List[int] = []
        for _ in range(max_new_tokens):
            ids_t = torch.tensor([cur_ids], dtype=torch.long, device=device)
            logits, _ = self.forward(img, ids_t, p_len, noisy_actions=None, tau=None)
            next_id = int(logits[0, -1].argmax(dim=-1).item())
            if next_id == eos_id:
                break
            generated.append(next_id)
            cur_ids.append(next_id)
        return generated


def compute_pi05_loss(
    model: MiniPi05,
    images: torch.Tensor,
    input_ids: torch.Tensor,
    text_prefix_lens: torch.Tensor,
    gt_actions: torch.Tensor,
    alpha: float = 1.0,
    pad_id: int = 0,
    tau: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ====================================================================
    TODO 3: 实现 Flow Matching 训练目标 + π0.5 公式 (1) 双 Loss
    ====================================================================
    公式回顾（见 π0.5 论文公式 (1)）：
      1. 采样时间步 τ ~ Uniform(0, 1)，形状 (B, 1, 1)（若参数 tau 已传入则直接使用，方便单测）；
      2. 采样标准高斯噪声 ω ~ N(0, I)，形状与 gt_actions 相同 (B, H, d)（若 noise 已传入则直接使用）；
      3. 线性插值构造加噪动作块：a^{τ, ω} = τ * gt_actions + (1 - τ) * ω
      4. 构造速度场真值目标：u = ω - gt_actions
      5. 调用 model(images, input_ids, text_prefix_lens, noisy_actions=..., tau=...)
         得到 (vlm_logits, pred_v)
      6. 分别计算：
         - ce_loss：直接复用 Stage 1 写的 compute_vlm_loss(...)
         - fm_loss：F.mse_loss(pred_v, u)
         - total_loss = ce_loss + alpha * fm_loss

    返回:
      (total_loss, ce_loss, fm_loss) 三个标量张量。
    """
    B = input_ids.shape[0]
    device = images.device
    if tau is None:
        tau = torch.rand((B, 1, 1), device=device, dtype=torch.float32)
    if noise is None:
        noise = torch.randn_like(gt_actions, device=device, dtype=torch.float32)
    noisy_action = tau * gt_actions + (1-tau) * noise
    u = noise - gt_actions
    vlm_logits, pred_v = model(images, input_ids,text_prefix_lens, noisy_action, tau)
    ce_loss = compute_vlm_loss(vlm_logits, input_ids, model.cfg.num_vis_tokens, text_prefix_lens, pad_id)
    fm_loss = F.mse_loss(pred_v, u)
    total_loss = ce_loss + alpha * fm_loss
    return (total_loss, ce_loss, fm_loss)

@torch.no_grad()
def sample_actions_flow_matching(
    model: MiniPi05,
    images: torch.Tensor,
    input_ids: torch.Tensor,
    text_prefix_lens: torch.Tensor,
    num_steps: int = 10,
    init_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    ====================================================================
    TODO 4: 实现 Flow Matching 多步 Euler 去噪积分推理
    ====================================================================
    输入:
      model:            MiniPi05 模型
      images:           (B, 3, 64, 64)
      input_ids:        (B, L_txt) —— 推理时已包含大指令 + 生成好的子任务文本！
      text_prefix_lens: (B,)
      num_steps:        int，去噪步数（论文默认 10 步）
      init_noise:       可选 (B, H, d)，若未传入则从标准正态分布 N(0, I) 采样

    提示（警惕正负号！）：
      - 起点：τ = 0 时 x = ω（纯噪声），步长 dt = 1.0 / num_steps
      - 每步 k = 0, 1, ..., num_steps - 1：在 τ_k = k * dt 处调用模型预测速度场 pred_v
      - 结合 TODO 3 中目标速度 u = ω - a 的方向，更新 x，走完 num_steps 步收敛到真动作 a！

    返回:
      actions: (B, H, d) 连续动作块。
    """
    B = images.shape[0]
    if init_noise is None:
        init_noise = torch.randn((B, model.cfg.chunk_size, model.cfg.action_dim), device=images.device, dtype=torch.float32)
    dt = 1.0 / num_steps
    x = init_noise.clone()
    for k in range(num_steps):
        tau = torch.full((B, 1, 1), k * dt, device=images.device, dtype=torch.float32)
        _, pred_v = model(images, input_ids,text_prefix_lens, x, tau)
        x = x - dt * pred_v
    return x