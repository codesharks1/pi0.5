"""【难度 B：Mini-PaliGemma 左脑全栈手搓挑战】

不破坏已通关的 model.py！本文件用于“以搓代讲”反复手搓左脑全链路，
同时可直接作为 B 站 Lesson 2「看懂论文 = 会写代码？自测挑战」的实操素材。

保留了基础搬砖层（Config / RMSNorm / SwiGLUMLP / __init__ 权重定义 / generate），
其余 7 个核心方法全部留空，只给出“要干什么 + 输入输出形状”：

  TODO 1: MultiHeadAttention.forward         — 多头缩放点积注意力（兼容无 mask / 有 mask）
  TODO 2: TransformerBlock.forward           — Pre-Norm 双残差 Block
  TODO 3: MiniSigLIP.patchify_and_embed      — 图像切 Patch + 视觉位置编码
  TODO 4: MiniPaliGemma.build_multimodal_inputs — 视觉/文本并轨拼接 + 位置编码
  TODO 5: build_paligemma_attention_mask     — Prefix 双向 + Suffix 因果 + Pad 隔离
  TODO 6: MiniPaliGemma.forward              — 串联整颗左脑前向（支持 return_hidden）
  TODO 7: compute_vlm_loss                   — Next-Token Shift + -100 Loss Mask

每写完一关，运行验收：
    python test_practice.py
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
    """标准多头注意力（SigLIP 与 Mini-Gemma 共用）。"""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        TODO 1: 实现多头缩放点积注意力。

        这个函数要干什么：
            把输入 x 投影并拆成多头 Q/K/V，计算 Scaled Dot-Product Attention；
            若传入了 attn_mask（True=允许看，False=屏蔽），则屏蔽 False 位置且避免整行全屏蔽出 NaN；
            最后合并多头并过 self.out_proj 输出。
        输入:
            x:         (B, T, D)
            attn_mask: None（全双向）或 (B, 1, T, T) bool
        返回:
            out:       (B, T, D)
        """
        B, T, D = x.shape
        # qkv的大小是(B, T, 3xD)
        q, k, v = (
            t.reshape((B, T, self.n_heads, self.head_dim)).transpose(1,2)
            for t in self.qkv(x).chunk(3, dim=-1)
        )
        scores = (q @ k.transpose(-2,-1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        # 大小是(B, n_heads, T, attn_dim)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        # 大小是(B, n_heads, T, attn_dim)
        out = (weights @ v).transpose(1,2).reshape((B, T, D))
        out_proj = self.out_proj(out)
        return out_proj



class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, ffn_mult)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        TODO 2: 实现 Pre-RMSNorm 残差 Transformer Block。

        这个函数要干什么：
            先做归一化 -> 自注意力（传入 attn_mask）-> 残差相加；
            再做归一化 -> SwiGLU MLP -> 残差相加。

        输入:
            x:         (B, T, D)
            attn_mask: None 或 (B, 1, T, T) bool
        返回:
            out:       (B, T, D)
        """
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        out = x + self.mlp(self.norm2(x))
        return out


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
        TODO 3: 图像切 Patch 并加上视觉位置编码。

        这个函数要干什么：
            用 self.patch_proj 把图像切成不重叠的 patch 网格，在不搅乱空间顺序的前提下
            转成视觉 Token 序列，并加上 self.vis_pos_embed。

        输入:
            images:     (B, 3, 64, 64)
        返回:
            vis_tokens: (B, N_vis, D)
        """
        # 输出的大小是（B，128，8，8）
        proj = self.patch_proj(images)
        # 当前的大小是(B, 128, 64)
        proj = proj.flatten(2)
        proj = proj.transpose(1,2)
        return proj + self.vis_pos_embed
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.patchify_and_embed(images)
        for blk in self.blocks:
            x = blk(x, attn_mask=None)  # SigLIP 内部全双向
        return self.norm(x)


def build_paligemma_attention_mask(
    prefix_lens: torch.Tensor,
    total_len: int,
    pad_mask: torch.Tensor,
) -> torch.Tensor:
    """
    TODO 5: 构造 PaliGemma 混合 2D Attention Mask。

    这个函数要干什么：
        为每个样本构造可见性矩阵（True=允许看，False=屏蔽）：
        - Prefix 内部（下标 < prefix_lens[b]）全双向互看，但严禁看 Suffix；
        - Suffix 内部（下标 >= prefix_lens[b]）可看全 Prefix + 自己及之前的 Suffix（因果）；
        - 任何位置的 Key 若是 <pad>（pad_mask[b, j] == True），一律屏蔽。

    输入:
        prefix_lens: (B,) long，已包含视觉 token 数的总 Prefix 长度
        total_len:   int，总序列长度 T = N_vis + L_txt
        pad_mask:    (B, T) bool，True 表示 <pad>
    返回:
        attn_mask:   (B, 1, T, T) bool
    """

    attn_mask = torch.tril(torch.ones((total_len,total_len),device=prefix_lens.device,dtype=torch.bool))
    # 当前的大小是(B,T,T)
    attn_mask = attn_mask.unsqueeze(0).repeat(prefix_lens.shape[0], 1, 1)
    for b in range(prefix_lens.shape[0]):
        p = int(prefix_lens[b])
        attn_mask[b,:p,:p] = True
    if pad_mask is not None:
        # 当前的大小是(B,1,T)
        pad_mask = pad_mask.bool().unsqueeze(1)
        attn_mask = attn_mask & ~pad_mask
    attn_mask = attn_mask.unsqueeze(1)
    return attn_mask

def compute_vlm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    num_vis_tokens: int,
    text_prefix_lens: torch.Tensor,
    pad_id: int = 0,
) -> torch.Tensor:
    """
    TODO 7: 计算 VLM 单一 Cross-Entropy Loss。

    这个函数要干什么：
        构造完整序列标签（视觉位、文本 Prefix 位、以及 <pad> 位全部标为 -100 不算 Loss），
        按 Next-Token Prediction 错位 1 格对齐（确保 <sep> 预测答案第 1 个词），
        用 F.cross_entropy(..., ignore_index=-100) 返回标量 Loss。

    输入:
        logits:           (B, N_vis + L_txt, V)
        input_ids:        (B, L_txt) long
        num_vis_tokens:   int
        text_prefix_lens: (B,) long（含 <sep>）
        pad_id:           int
    返回:
        loss:             标量 float 张量 ()
    """
    image = torch.full((input_ids.shape[0],num_vis_tokens), -100, device=input_ids.device, dtype=input_ids.dtype)
    # 大小是（B，L_txt）
    label = input_ids.clone()
    for b in range(text_prefix_lens.shape[0]):
        label[b,:text_prefix_lens[b]] = -100
    label[label == pad_id] = -100
    label = torch.cat([image, label],dim=1)
    # 大小是（B，T，V）
    logits = logits[:,:-1]
    # 大小是（B，T）
    label = label[:,1:]
    # 变成（BxT,V）
    logits = logits.reshape(-1,logits.shape[2])
    # 变成（BxT）
    label = label.reshape(-1)
    loss = F.cross_entropy(logits, label, ignore_index=-100)
    return loss
    
class MiniPaliGemma(nn.Module):
    """缩微版 PaliGemma + π0.5 左半边。"""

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
        TODO 4: 多模态输入拼接与位置编码。

        这个函数要干什么：
            图像过 vision_encoder + mm_projector，文本过 text_embed，
            按 [视觉在前, 文本在后] 沿序列维拼接，再叠上对应长度的 self.llm_pos_embed。

        输入:
            images:    (B, 3, 64, 64)
            input_ids: (B, L_txt) long
        返回:
            x:         (B, N_vis + L_txt, D)
        """
        vis_token = self.vision_encoder(images)
        # 大小变成了
        vis_token = self.mm_projector(vis_token)
        txt_token = self.text_embed(input_ids)
        # 大小是（B，vis_token+txt_token）
        x = torch.cat([vis_token, txt_token], dim=1)
        T = x.shape[1]
        pos_emb = self.llm_pos_embed[:,:T]
        x = x + pos_emb
        return x
    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        text_prefix_lens: torch.Tensor,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        TODO 6: 串联整颗 Mini-PaliGemma 前向传播。

        这个函数要干什么：
            1. 调 build_multimodal_inputs 拿到完整多模态序列 x；
            2. 拼出整条序列的 pad_mask（视觉位永不为 pad，文本位等于 cfg.pad_id 为 pad）
               与总 prefix 长度（text_prefix_lens + num_vis_tokens），调用 build_paligemma_attention_mask；
            3. 逐层过 self.llm_blocks -> self.llm_norm 得到隐藏态 h -> self.lm_head 得到 logits；
            4. 若 return_hidden=True 返回 (logits, h)，否则返回 logits。

        输入:
            images:           (B, 3, 64, 64)
            input_ids:        (B, L_txt) long
            text_prefix_lens: (B,) long
            return_hidden:    bool
        返回:
            logits (B, T, V) 或 (logits, h)
        """
        x = self.build_multimodal_inputs(images=images, input_ids=input_ids)
        vis_pad = torch.zeros((input_ids.shape[0], self.cfg.num_vis_tokens), device=input_ids.device, dtype=torch.bool)
        txt_pad = input_ids == self.cfg.pad_id
        pad = torch.cat([vis_pad, txt_pad], dim=1)
        prefix_len = text_prefix_lens + self.cfg.num_vis_tokens
        pad_mask = build_paligemma_attention_mask(prefix_len, self.cfg.num_vis_tokens + input_ids.shape[1], pad)
        for layer in self.llm_blocks:
            x = layer(x,pad_mask)
        h = self.llm_norm(x)
        logits = self.lm_head(h)
        if return_hidden:
            return (logits, h)
        return logits

    @torch.no_grad()
    def generate(
        self,
        image: torch.Tensor,
        prefix_ids: List[int],
        eos_id: int,
        max_new_tokens: int = 8,
    ) -> List[int]:
        """贪心自回归解码（搬砖层：已实现）。"""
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
