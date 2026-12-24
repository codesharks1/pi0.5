"""【难度 B 专属 10 关严苛自测套件】对应 practice_model.py

在原 test_homework.py 的 8 关基础上，新增前 2 关专门检验手搓的
MultiHeadAttention 与 TransformerBlock，一共 10 关：
  - 关 1: TODO 1 | MultiHeadAttention 形状、Mask 零泄露、全屏蔽行不爆 NaN
  - 关 2: TODO 2 | TransformerBlock Pre-Norm 双残差与梯度回传
  - 关 3~10: 原 Stage 1 全部 8 关严苛防作弊单测（Patchify / 拼接 / Mask / Loss / 端到端）

运行方式：
    python test_practice.py
"""

from __future__ import annotations

import sys
import traceback

import torch
import torch.nn.functional as F

from practice_model import (
    MiniPaliGemma,
    MiniPaliGemmaConfig,
    MultiHeadAttention,
    TransformerBlock,
    build_paligemma_attention_mask,
    compute_vlm_loss,
)


def make_model(seed: int = 0) -> MiniPaliGemma:
    torch.manual_seed(seed)
    cfg = MiniPaliGemmaConfig(
        img_size=64,
        patch_size=8,
        d_model=32,
        n_heads=4,
        vision_layers=1,
        llm_layers=2,
        vocab_size=50,
        pad_id=0,
    )
    model = MiniPaliGemma(cfg)
    model.eval()
    return model


# ====================================================================
# New Tests: MultiHeadAttention & TransformerBlock
# ====================================================================
def test_0a_mha_exact_mask_and_nan_safety() -> None:
    """检查 MHA 形状、缩放因子、Mask 严防泄密、以及全 False 行不爆 NaN！"""
    torch.manual_seed(11)
    mha = MultiHeadAttention(d_model=32, n_heads=4)
    mha.eval()
    x1 = torch.randn(2, 5, 32)
    x2 = x1.clone()
    x2[:, 4] += 50.0  # 剧烈改动最后一个 token

    # 1) 无 mask（SigLIP 全双向）：改第 4 个 token，第 0 个输出必须跟着变
    y_bi_1 = mha(x1, attn_mask=None)
    y_bi_2 = mha(x2, attn_mask=None)
    assert y_bi_1.shape == (2, 5, 32), f"期望 (2, 5, 32)，实际 {tuple(y_bi_1.shape)}"
    assert (y_bi_2[:, 0] - y_bi_1[:, 0]).abs().max().item() > 1e-4, "无 mask 时应为全双向，第 0 位应受第 4 位影响！"

    # 2) 因果 mask：改第 4 个 token，前 4 个位置输出变化必须为 0
    causal = torch.tril(torch.ones((5, 5), dtype=torch.bool)).unsqueeze(0).unsqueeze(0).repeat(2, 1, 1, 1)
    y_c_1 = mha(x1, attn_mask=causal)
    y_c_2 = mha(x2, attn_mask=causal)
    leak = (y_c_2[:, :4] - y_c_1[:, :4]).abs().max().item()
    assert leak < 1e-5, f"MHA 屏蔽失效！改第 4 位导致前 4 位泄密 (diff={leak:.6f})"

    # 3) 整行全 False 防爆 NaN 测试
    mask_empty_row = causal.clone()
    mask_empty_row[:, :, 4, :] = False
    y_safe = mha(x1, attn_mask=mask_empty_row)
    assert torch.isfinite(y_safe).all(), "当某行全被 mask 为 False 时输出出现 NaN/Inf！忘了 nan_to_num？"

    # 4) 与 PyTorch 官方 SDPA 精确对拍（专抓除以 sqrt(n_heads) 等缩放写错！）
    with torch.no_grad():
        B, T, D = x1.shape
        q, k, v = [
            t.reshape(B, T, mha.n_heads, mha.head_dim).transpose(1, 2)
            for t in mha.qkv(x1).chunk(3, dim=-1)
        ]
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=causal)
        ref = mha.out_proj(ref.transpose(1, 2).reshape(B, T, D))
    err = (y_c_1 - ref).abs().max().item()
    assert err < 1e-5, f"MHA 数值与标准 SDPA 不一致 (max_err={err:.6f})！请核对缩放系数是否为 sqrt(head_dim)。"


def test_0b_transformer_block_residual_and_grad() -> None:
    """检查 TransformerBlock Pre-Norm 残差流与完整梯度回传。"""
    torch.manual_seed(12)
    blk = TransformerBlock(d_model=32, n_heads=4, ffn_mult=2)
    blk.train()
    x = torch.randn(2, 6, 32, requires_grad=True)

    # 若把 out_proj 和 w_down 置零，纯残差连接必须让输出严格等于输入 x！
    with torch.no_grad():
        blk_zero = TransformerBlock(d_model=32, n_heads=4, ffn_mult=2)
        blk_zero.attn.out_proj.weight.zero_()
        blk_zero.mlp.w_down.weight.zero_()
        y_id = blk_zero(x.detach(), attn_mask=None)
    assert torch.allclose(y_id, x.detach(), atol=1e-6), "残差连接写错！零权重分支时输出应严格等于输入 x！"

    # 正常前向 + 反向，确认 norm1/attn/norm2/mlp 全部收到梯度
    y = blk(x, attn_mask=None)
    assert y.shape == (2, 6, 32)
    y.pow(2).mean().backward()
    for name, param in [
        ("norm1", blk.norm1.weight),
        ("attn.qkv", blk.attn.qkv.weight),
        ("norm2", blk.norm2.weight),
        ("mlp.w_up", blk.mlp.w_up.weight),
    ]:
        assert param.grad is not None, f"TransformerBlock.{name} 没有收到梯度！"


# ====================================================================
# Original 8 Stage 1 Tests (针对 practice_model)
# ====================================================================
def test_1a_patchify_shape_and_spatial_order() -> None:
    model = make_model()
    img1 = torch.zeros(2, 3, 64, 64)
    img2 = img1.clone()
    img2[0, :, :8, :8] = 1.0

    out1 = model.vision_encoder.patchify_and_embed(img1)
    out2 = model.vision_encoder.patchify_and_embed(img2)

    assert out1.shape == (2, 64, 32), f"期望形状 (2, 64, 32)，实际得到 {tuple(out1.shape)}"
    diff = (out2[0] - out1[0]).abs().max(dim=-1).values
    assert diff[0].item() > 1e-4, "修改左上角 8x8 像素后，第 0 个 visual token 应该发生变化！"
    assert diff[1:].max().item() < 1e-6, "修改左上角 8x8 像素后，其它 63 个 visual token 不应该变化！"


def test_1b_multimodal_concat_order_and_grad() -> None:
    model = make_model()
    model.train()
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 7, 2, 0], [4, 3, 8, 9, 2, 0]], dtype=torch.long)

    x = model.build_multimodal_inputs(imgs, ids)
    assert x.shape == (2, 64 + 6, 32), f"期望形状 (2, 70, 32)，实际得到 {tuple(x.shape)}"

    ids_perturbed = ids.clone()
    ids_perturbed[0, 0] = 12
    x2 = model.build_multimodal_inputs(imgs, ids_perturbed)
    vis_diff = (x2[0, :64] - x[0, :64]).abs().max().item()
    txt_diff = (x2[0, 64] - x[0, 64]).abs().max().item()
    assert vis_diff < 1e-6, f"修改文本 token 竟改变了前 64 个视觉输入位 (diff={vis_diff})！"
    assert txt_diff > 1e-4, "修改文本第 0 个 token 后，位置 64 的输入特征应该发生变化！"

    x.pow(2).mean().backward()
    assert model.vision_encoder.patch_proj.weight.grad is not None, "梯度没有传回 patch_proj！"
    assert model.text_embed.weight.grad is not None, "梯度没有传回 text_embed！"


def test_2a_mask_truth_table() -> None:
    prefix_lens = torch.tensor([3, 4], dtype=torch.long)
    pad_mask = torch.tensor(
        [
            [False, False, False, False, False, True],
            [False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    mask = build_paligemma_attention_mask(prefix_lens, total_len=6, pad_mask=pad_mask)
    assert mask.shape == (2, 1, 6, 6), f"期望 (2, 1, 6, 6)，实际 {tuple(mask.shape)}"
    assert mask.dtype == torch.bool, f"mask 必须是 torch.bool，实际是 {mask.dtype}"

    expected_0 = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 0],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask[0, 0], expected_0), (
        f"样本 0 的 Mask 不匹配！\n你的输出:\n{mask[0, 0].int()}\n期望:\n{expected_0.int()}"
    )

    expected_1 = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask[1, 0], expected_1), (
        f"样本 1 的 Mask 不匹配！\n你的输出:\n{mask[1, 0].int()}\n期望:\n{expected_1.int()}"
    )


def test_2b_no_suffix_to_prefix_leakage() -> None:
    model = make_model()
    img = torch.randn(1, 3, 64, 64)
    ids1 = torch.tensor([[4, 5, 3, 10, 11, 2]], dtype=torch.long)
    ids2 = torch.tensor([[4, 5, 3, 25, 26, 2]], dtype=torch.long)
    p_len = torch.tensor([3], dtype=torch.long)

    _, h1 = model(img, ids1, p_len, return_hidden=True)
    _, h2 = model(img, ids2, p_len, return_hidden=True)

    leak = (h2[0, : 64 + 3] - h1[0, : 64 + 3]).abs().max().item()
    assert leak < 1e-5, f"严重泄密！改动 Suffix 后 Prefix 隐藏状态变了 (diff={leak:.6f})！"


def test_2c_prefix_bidirectional_cross_modal() -> None:
    model = make_model()
    img = torch.randn(1, 3, 64, 64)
    ids1 = torch.tensor([[4, 5, 3, 10, 2, 0]], dtype=torch.long)
    ids2 = torch.tensor([[4, 19, 3, 10, 2, 0]], dtype=torch.long)
    p_len = torch.tensor([3], dtype=torch.long)

    _, h1 = model(img, ids1, p_len, return_hidden=True)
    _, h2 = model(img, ids2, p_len, return_hidden=True)

    vis0_diff = (h2[0, 0] - h1[0, 0]).abs().max().item()
    assert vis0_diff > 1e-4, "改动文本 Prefix 后，第 0 个视觉 token 毫无变化！Prefix 内部必须全双向！"


def test_2d_suffix_causal_and_pad_isolation() -> None:
    model = make_model()
    img = torch.randn(1, 3, 64, 64)
    p_len = torch.tensor([3], dtype=torch.long)

    ids1 = torch.tensor([[4, 5, 3, 10, 11, 2]], dtype=torch.long)
    ids2 = torch.tensor([[4, 5, 3, 10, 33, 2]], dtype=torch.long)
    _, h1 = model(img, ids1, p_len, return_hidden=True)
    _, h2 = model(img, ids2, p_len, return_hidden=True)

    assert (h2[0, 67] - h1[0, 67]).abs().max().item() < 1e-5, "Suffix 偷看了未来！"
    assert (h2[0, 68] - h1[0, 68]).abs().max().item() > 1e-4, "Suffix 第 2 词本身应变化！"

    ids_pad = torch.tensor([[4, 5, 3, 10, 2, 0]], dtype=torch.long)
    _, hp1 = model(img, ids_pad, p_len, return_hidden=True)
    with torch.no_grad():
        model.text_embed.weight[0].add_(50.0)
    _, hp2 = model(img, ids_pad, p_len, return_hidden=True)
    non_pad_diff = (hp2[0, : 64 + 5] - hp1[0, : 64 + 5]).abs().max().item()
    assert non_pad_diff < 1e-5, f"Pad 泄露！(diff={non_pad_diff:.6f})"


def test_3a_exact_loss_alignment_and_sep_boundary() -> None:
    torch.manual_seed(7)
    B, N_vis, L_txt, V = 2, 4, 6, 12
    input_ids = torch.tensor([[5, 6, 3, 8, 2, 0], [5, 3, 9, 10, 2, 0]], dtype=torch.long)
    text_prefix_lens = torch.tensor([3, 2], dtype=torch.long)
    logits = torch.randn(B, N_vis + L_txt, V, requires_grad=True)

    got = compute_vlm_loss(logits, input_ids, N_vis, text_prefix_lens, pad_id=0)
    assert got.dim() == 0, f"Loss 必须是标量，实际 shape={tuple(got.shape)}"

    pairs = [(0, 6, 8), (0, 7, 2), (1, 5, 9), (1, 6, 10), (1, 7, 2)]
    expected = torch.stack(
        [F.cross_entropy(logits[b, pos].unsqueeze(0), torch.tensor([tgt])) for b, pos, tgt in pairs]
    ).mean()
    assert torch.allclose(got, expected, atol=1e-5), (
        f"Loss 不匹配！你的输出={got.item():.6f}，期望={expected.item():.6f}"
    )

    got.backward()
    grad_norm = logits.grad.abs().sum(dim=-1)
    active_set = {(b, pos) for b, pos, _ in pairs}
    for b in range(B):
        for pos in range(N_vis + L_txt):
            g = grad_norm[b, pos].item()
            if (b, pos) in active_set:
                assert g > 1e-6, f"位置 (b={b}, pos={pos}) 梯度为 0！"
            else:
                assert g < 1e-7, f"位置 (b={b}, pos={pos}) 不应参与 Loss，但梯度非零 ({g:.6f})！"


def test_3b_end_to_end_forward_backward() -> None:
    model = make_model()
    model.train()
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 10, 11, 2, 0, 0], [4, 3, 12, 2, 0, 0, 0, 0]], dtype=torch.long)
    p_lens = torch.tensor([3, 2], dtype=torch.long)

    logits = model(imgs, ids, p_lens)
    loss = compute_vlm_loss(logits, ids, model.cfg.num_vis_tokens, p_lens, pad_id=0)
    assert torch.isfinite(loss), f"Loss 出现 NaN/Inf: {loss}"
    loss.backward()
    assert model.lm_head.weight.grad is not None
    assert model.vision_encoder.patch_proj.weight.grad is not None


def main() -> None:
    tests = [
        ("TODO 1  | MultiHeadAttention 精度 / Mask / 防 NaN", test_0a_mha_exact_mask_and_nan_safety),
        ("TODO 2  | TransformerBlock Pre-Norm 双残差与梯度", test_0b_transformer_block_residual_and_grad),
        ("TODO 3  | Patchify 形状与空间顺序", test_1a_patchify_shape_and_spatial_order),
        ("TODO 4  | 多模态拼接顺序与梯度回传", test_1b_multimodal_concat_order_and_grad),
        ("TODO 5  | Attention Mask 真值表核对", test_2a_mask_truth_table),
        ("TODO 6A | 反偷看测试 (Suffix -> Prefix 零泄露)", test_2b_no_suffix_to_prefix_leakage),
        ("TODO 6B | Prefix 双向测试 (指令 -> 视觉可见)", test_2c_prefix_bidirectional_cross_modal),
        ("TODO 6C | Suffix 因果 + Pad 隔离测试", test_2d_suffix_causal_and_pad_isolation),
        ("TODO 7A | Loss Shift & <sep> 边界精确核对", test_3a_exact_loss_alignment_and_sep_boundary),
        ("TODO 7B | 端到端 Forward + Loss + Backward", test_3b_end_to_end_forward_backward),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except NotImplementedError as e:
            print(f"[TODO] {name} -> {e}")
        except AssertionError as e:
            print(f"[FAIL] {name}\n       {e}")
        except Exception:
            print(f"[ERR ] {name}")
            traceback.print_exc(limit=3)

    print(f"\n难度 B 左脑全栈挑战: {passed}/{len(tests)} 通过")
    sys.exit(0 if passed == len(tests) else 1)


if __name__ == "__main__":
    main()
