"""Mini-PaliGemma + π0.5 左半边 纯 PyTorch 骨架（约 220 行）。

参考开源实现（详见 README.md 对比）：
- google-research/big_vision (PaliGemma 官方 JAX 参考)
- hkproj/pytorch-paligemma (PyTorch 教学复现)
- Physical-Intelligence/openpi (π0 / π0.5 架构与离散动作/子任务接口)

【教练模式分工说明】
- 本文件已写好常规网络模块（RMSNorm / SwiGLU / MultiHeadAttention / TransformerBlock / generate）。
- 下面标记了 3 处 `TODO`（核心竞争力部分），已留空并抛出 NotImplementedError，请你亲自补全：
    TODO 1: MiniSigLIP.patchify_and_embed + MiniPaliGemma.build_multimodal_inputs
            （图像切 Patch、Tensor 维度流向、视觉+文本多模态拼接）
    TODO 2: build_paligemma_attention_mask
            （PaliGemma 核心：Prefix 双向 + Suffix 因果 + Pad 屏蔽的 2D Attention Mask）
    TODO 3: compute_vlm_loss
            （Next-Token Shift 对齐 + 仅对 Suffix 算 Cross-Entropy 的 -100 Loss Mask）

每完成一处，直接运行 `python test_homework.py` 验收！
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MiniPaliGemmaConfig:
    img_size: int = 64
    patch_size: int = 8  # (64/8) * (64/8) = 64 visual tokens
    d_model: int = 128
    n_heads: int = 4
    vision_layers: int = 2
    llm_layers: int = 4
    ffn_mult: int = 4
    max_seq_len: int = 96  # 64 vis + <=32 text
    vocab_size: int = 64
    pad_id: int = 0

    @property
    def num_vis_tokens(self) -> int:
        assert self.img_size % self.patch_size == 0
        grid = self.img_size // self.patch_size
        return grid * grid


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, ffn_mult: int = 4) -> None:
        super().__init__()
        hidden = d_model * ffn_mult
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MultiHeadAttention(nn.Module):
    """显式手写注意力，便于透明验证 2D Attention Mask。"""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (B, T, D)
            attn_mask: 可选，(B, 1, T, T) bool 张量；True 表示允许 attend，False 表示屏蔽。
        """
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # 各为 (B, T, H, Dh)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, T)
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)

        out = torch.matmul(weights, v)  # (B, H, T, Dh)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, ffn_mult)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniSigLIP(nn.Module):
    """缩微版 SigLIP 视觉编码器（全双向 ViT）。"""

    def __init__(self, cfg: MiniPaliGemmaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_proj = nn.Conv2d(
            in_channels=3,
            out_channels=cfg.d_model,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
        )
        self.vis_pos_embed = nn.Parameter(
            torch.randn(1, cfg.num_vis_tokens, cfg.d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.ffn_mult) for _ in range(cfg.vision_layers)]
        )
        self.norm = RMSNorm(cfg.d_model)

    def patchify_and_embed(self, images: torch.Tensor) -> torch.Tensor:
        """
        ====================================================================
        TODO 1A: 图像切 Patch 并加上视觉位置编码
        ====================================================================
        输入:
            images: (B, 3, 64, 64) float32 图像张量
        要求:
            1. 用 self.patch_proj 将图像切成 8x8 个不重叠 patch，得到 (B, D, H_p, W_p)
            2. 正确展平空间维度并调整轴顺序，变成 (B, N_vis, D)，其中 N_vis = 64
               （注意：严禁直接 .view(B, 64, D) 把通道维和空间维混在一起！
                 第 0 个 visual token 必须严格对应图像左上角第一个 8x8 patch！）
            3. 加上 self.vis_pos_embed
        返回:
            vis_tokens: (B, N_vis, D)
        """
        image_conv = self.patch_proj(images)
        image_token = image_conv.flatten(2,3).transpose(1, 2)
        vis_token = image_token + self.vis_pos_embed
        return vis_token
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.patchify_and_embed(images)
        for blk in self.blocks:
            x = blk(x, attn_mask=None)  # SigLIP 内部是全双向注意力
        return self.norm(x)


def build_paligemma_attention_mask(
    prefix_lens: torch.Tensor,
    total_len: int,
    pad_mask: torch.Tensor,
) -> torch.Tensor:
    """
    ====================================================================
    TODO 2: 构造 PaliGemma 核心 2D Attention Mask（Prefix 双向 + Suffix 因果）
    ====================================================================
    输入:
        prefix_lens: (B,) long 张量，表示每个样本的【总 Prefix 长度】，
                     即 N_vis + text_prefix_len（包含末尾的 <sep> token）。
        total_len:   int，总序列长度 T = N_vis + L_txt。
        pad_mask:    (B, T) bool 张量，True 表示该位置是 <pad>，False 表示有效 token。

    语义规则（对 batch 内每个样本 b，query 位置 i ∈ [0, T)，key 位置 j ∈ [0, T)）：
        位置 i 允许 attend 到位置 j（mask[b, 0, i, j] == True），当且仅当同时满足：
        1. Key 有效性：位置 j 不能是 <pad>（即 ~pad_mask[b, j]）；
        2. 区域可见性：
           - 若 i < prefix_lens[b]（i 在 Prefix 内，含视觉和文本指令）：
               允许看所有 Prefix 位置（j < prefix_lens[b]），【禁止】偷看任何 Suffix（j >= prefix_lens[b]）！
           - 若 i >= prefix_lens[b]（i 在 Suffix 内，待预测答案/动作）：
               允许看所有 Prefix 以及自己和之前的 Suffix（即 j <= i），【禁止】偷看未来（j > i）！

    返回:
        attn_mask: (B, 1, T, T) bool 张量，True = 允许 attend，False = 屏蔽。
                   （设备应与 prefix_lens / pad_mask 一致）
    """
    # 创建一个nxn的矩阵
    causal_mask = torch.tril(torch.ones((total_len, total_len), dtype=torch.bool, device=prefix_lens.device))
    # 复制到每一个批次
    causal_mask = causal_mask.unsqueeze(0).repeat(prefix_lens.shape[0], 1, 1)
    # 给图文的位置全部设置为True（可以互相看）
    for b in range (prefix_lens.shape[0]):
        p = int(prefix_lens[b])
        causal_mask[b, :p, :p] = True
    # 给pad的位置弄成False
    if pad_mask is not None:
        pad_mask = pad_mask.bool().unsqueeze(1)
        causal_mask = causal_mask & ~pad_mask
    # 补齐多头
    causal_mask = causal_mask.unsqueeze(1)
    return causal_mask

def compute_vlm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    num_vis_tokens: int,
    text_prefix_lens: torch.Tensor,
    pad_id: int = 0,
) -> torch.Tensor:
    """
    ====================================================================
    TODO 3: 计算单一 Cross-Entropy Loss（Next-Token Shift + -100 Loss Mask）
    ====================================================================
    背景：
        输入给 LLM 的完整序列顺序是：
            [vis_0, ..., vis_{N_vis-1}, txt_0, ..., txt_{P-1}(<sep>), txt_P(答案第1词), ..., <eos>, <pad>...]
        模型输出 logits 形状为 (B, N_vis + L_txt, V)。

    输入:
        logits:           (B, N_vis + L_txt, V) float 张量
        input_ids:        (B, L_txt) long 张量（仅文本部分，对应序列的后 L_txt 个位置）
        num_vis_tokens:   int，视觉 token 数量（64）
        text_prefix_lens: (B,) long 张量，文本侧 Prefix 长度 P（包含 <sep>）
        pad_id:           int，padding token 的 id（默认 0）

    要求（请务必画草图核对下标，避开 off-by-one 经典坑！）：
        1. Next-Token Prediction 对齐：
           - 完整序列中位置 t 的 logit 负责预测位置 t + 1 的 token。
           - 特别注意：文本 Prefix 最后一个 token（即 <sep>，它在 input_ids 里的下标是 P - 1）
             对应的 logit 必须负责预测 Suffix 的【第 1 个 token】（input_ids 下标 P）！
        2. 构造 labels，仅对 Suffix（含末尾 <eos>）计算 Cross-Entropy：
           - 所有视觉位置：不计算 Loss（label = -100）
           - 所有文本 Prefix 位置（input_ids 下标 < P）：不计算 Loss（label = -100）
           - 所有 <pad> 位置（input_ids == pad_id）：不计算 Loss（label = -100）
           - 所有有效 Suffix 位置（下标 >= P 且 != pad_id）：保留原始 token id 参与 Loss！
        3. 调用 F.cross_entropy(..., ignore_index=-100) 返回标量 Loss。

    返回:
        loss: 标量 float 张量，shape == ()
    """
    input_clone = input_ids.clone()
    B = input_clone.shape[0]
    for b in range(B):
        # 把题干的位置设置成-100，不计算损失
        input_clone[b, :text_prefix_lens[b]] = -100
    # 把pad位置弄成-100
    input_clone[input_clone == pad_id] = -100 
    # 把图拼接到文本前面，方便错位算
    input_vis = torch.full((input_clone.shape[0], num_vis_tokens), -100, dtype=input_ids.dtype, device=input_ids.device)

    input_clone = torch.cat([input_vis, input_clone], dim=1)
    # 错位对齐，logits不要最后一个
    # input不要第一个
    logits = logits[:,:-1,:]
    input_clone = input_clone[:,1:]
    
    logits = logits.reshape(-1, logits.shape[2])
    input_clone = input_clone.reshape(-1)
    loss = F.cross_entropy(logits, input_clone, ignore_index=-100)
    return loss

    
class MiniPaliGemma(nn.Module):
    """缩微版 PaliGemma + π0.5 左半边（视觉编码 + 多模态投影 + 4 层 Mini-Gemma）。"""

    def __init__(self, cfg: MiniPaliGemmaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision_encoder = MiniSigLIP(cfg)
        self.mm_projector = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.text_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.llm_pos_embed = nn.Parameter(
            torch.randn(1, cfg.max_seq_len, cfg.d_model) * 0.02
        )
        self.llm_blocks = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.ffn_mult) for _ in range(cfg.llm_layers)]
        )
        self.llm_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def build_multimodal_inputs(
        self, images: torch.Tensor, input_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        ====================================================================
        TODO 1B: 视觉编码 + 多模态投影 + [Visual, Text] 序列拼接 + 位置编码
        ====================================================================
        输入:
            images:    (B, 3, 64, 64) float32
            input_ids: (B, L_txt) long
        要求:
            1. images -> self.vision_encoder -> self.mm_projector 得到 vis_emb (B, N_vis, D)
            2. input_ids -> self.text_embed 得到 txt_emb (B, L_txt, D)
            3. 沿序列维 (dim=1) 将 [vis_emb, txt_emb] 拼成 (B, N_vis + L_txt, D)
               （视觉在前，文本在后，与 PaliGemma 一致）
            4. 加上对应长度的 self.llm_pos_embed[:, :T, :]
        返回:
            x: (B, N_vis + L_txt, D)
        """
        images = self.vision_encoder(images=images)
        images = self.mm_projector(images)
        txt_embed = self.text_embed(input_ids)
        images_txt = torch.cat((images,txt_embed), 1)
        T = images_txt.shape[1]
        vlm_token = images_txt + self.llm_pos_embed[:, :T, :]
        return vlm_token
    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        text_prefix_lens: torch.Tensor,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, L_txt = input_ids.shape
        N_vis = self.cfg.num_vis_tokens
        T = N_vis + L_txt

        x = self.build_multimodal_inputs(images, input_ids)

        # 视觉 token 永远不是 pad；文本 token 中等于 pad_id 的是 pad
        vis_pad = torch.zeros((B, N_vis), dtype=torch.bool, device=input_ids.device)
        txt_pad = input_ids == self.cfg.pad_id
        pad_mask = torch.cat([vis_pad, txt_pad], dim=1)  # (B, T)

        total_prefix_lens = text_prefix_lens + N_vis  # (B,)
        attn_mask = build_paligemma_attention_mask(
            prefix_lens=total_prefix_lens,
            total_len=T,
            pad_mask=pad_mask,
        )

        for blk in self.llm_blocks:
            x = blk(x, attn_mask=attn_mask)
        h = self.llm_norm(x)
        logits = self.lm_head(h)
        if return_hidden:
            return logits, h
        return logits

    @torch.no_grad()
    def generate(
        self,
        image: torch.Tensor,
        prefix_ids: List[int],
        eos_id: int,
        max_new_tokens: int = 8,
    ) -> List[int]:
        """贪心自回归解码（搬砖层：已完整实现，等你的 TODO 1/2 通关即可直接运行）。"""
        self.eval()
        device = next(self.parameters()).device
        img = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)
        cur_ids = list(prefix_ids)
        prefix_len_tensor = torch.tensor([len(prefix_ids)], dtype=torch.long, device=device)

        generated: List[int] = []
        for _ in range(max_new_tokens):
            ids_t = torch.tensor([cur_ids], dtype=torch.long, device=device)
            logits = self.forward(img, ids_t, prefix_len_tensor)
            next_id = int(logits[0, -1].argmax(dim=-1).item())
            if next_id == eos_id:
                break
            generated.append(next_id)
            cur_ids.append(next_id)
        return generated
