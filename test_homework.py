"""严苛审稿人自测套件（搬砖层：已完整实现）。

专门检验你的 3 道核心填空题有没有真正写对，重点抓新手写 VLM 时最常踩的隐蔽 Bug：
- Task 1 (3 项测试): Patchify 空间顺序错乱（view 误用）、多模态拼接顺序与梯度回传
- Task 2 (4 项测试): Prefix 偷看 Suffix 泄密、Prefix 内部视觉看不到指令、Suffix 偷看未来、Pad 泄露
- Task 3 (2 项测试): Off-by-one 漏掉 <sep> 预测第 1 个答案词、Prefix/Pad 误算 Loss、梯度回传

运行方式：
    python test_homework.py
"""

from __future__ import annotations

import sys
import traceback

import torch
import torch.nn.functional as F

from model import (
    MiniPaliGemma,
    MiniPaliGemmaConfig,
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
# Task 1 Tests: Patchify & 多模态拼接
# ====================================================================
def test_1a_patchify_shape_and_spatial_order() -> None:
    """检查 (B, 64, D) 形状，且严查有没有错误 .view() 把空间维和通道维搅乱！"""
    model = make_model()
    img1 = torch.zeros(2, 3, 64, 64)
    img2 = img1.clone()
    # 只修改图像左上角第一个 8x8 patch（第 0 块）
    img2[0, :, :8, :8] = 1.0

    out1 = model.vision_encoder.patchify_and_embed(img1)
    out2 = model.vision_encoder.patchify_and_embed(img2)

    assert out1.shape == (2, 64, 32), f"期望形状 (2, 64, 32)，实际得到 {tuple(out1.shape)}"
    diff = (out2[0] - out1[0]).abs().max(dim=-1).values  # (64,)
    assert diff[0].item() > 1e-4, "修改左上角 8x8 像素后，第 0 个 visual token 应该发生变化！"
    assert diff[1:].max().item() < 1e-6, (
        "修改左上角 8x8 像素后，其它 63 个 visual token 不应该变化！"
        "（如果你直接用了 .view(B, 64, D) 而没做 flatten(2).transpose(1, 2)，就会触发这个报错！）"
    )


def test_1b_multimodal_concat_order_and_grad() -> None:
    """检查 [Visual(64), Text(L)] 拼接顺序、位置编码长度与梯度回传。"""
    model = make_model()
    model.train()
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 7, 2, 0], [4, 3, 8, 9, 2, 0]], dtype=torch.long)

    x = model.build_multimodal_inputs(imgs, ids)
    assert x.shape == (2, 64 + 6, 32), f"期望形状 (2, 70, 32)，实际得到 {tuple(x.shape)}"

    # 验证视觉在前、文本在后：只改变第 0 个文本 token，不应影响前 64 个视觉位置的输入特征
    ids_perturbed = ids.clone()
    ids_perturbed[0, 0] = 12
    x2 = model.build_multimodal_inputs(imgs, ids_perturbed)
    vis_diff = (x2[0, :64] - x[0, :64]).abs().max().item()
    txt_diff = (x2[0, 64] - x[0, 64]).abs().max().item()
    assert vis_diff < 1e-6, f"修改文本 token 竟改变了前 64 个视觉输入位 (diff={vis_diff})，拼接顺序错了！"
    assert txt_diff > 1e-4, "修改文本第 0 个 token 后，位置 64 的输入特征应该发生变化！"

    # 梯度必须能同时回到视觉编码器和文本 embedding
    loss = x.pow(2).mean()
    loss.backward()
    assert model.vision_encoder.patch_proj.weight.grad is not None, "梯度没有传回 patch_proj！"
    assert model.text_embed.weight.grad is not None, "梯度没有传回 text_embed！"


# ====================================================================
# Task 2 Tests: PaliGemma Prefix 双向 + Suffix 因果 Attention Mask
# ====================================================================
def test_2a_mask_truth_table() -> None:
    """直接核对小矩阵真值表（T=6, prefix_lens=[3, 4], 含 pad）。"""
    prefix_lens = torch.tensor([3, 4], dtype=torch.long)
    pad_mask = torch.tensor(
        [
            [False, False, False, False, False, True],  # 样本0: 位置5是pad
            [False, False, False, False, False, False],  # 样本1: 无pad
        ],
        dtype=torch.bool,
    )
    mask = build_paligemma_attention_mask(prefix_lens, total_len=6, pad_mask=pad_mask)
    assert mask.shape == (2, 1, 6, 6), f"期望 (2, 1, 6, 6)，实际 {tuple(mask.shape)}"
    assert mask.dtype == torch.bool, f"mask 必须是 torch.bool，实际是 {mask.dtype}"

    expected_0 = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],  # q=0 (prefix): 看全prefix，不看suffix
            [1, 1, 1, 0, 0, 0],  # q=1 (prefix)
            [1, 1, 1, 0, 0, 0],  # q=2 (prefix)
            [1, 1, 1, 1, 0, 0],  # q=3 (suffix): 看prefix+自己
            [1, 1, 1, 1, 1, 0],  # q=4 (suffix): 看prefix+3,4，不看pad(5)
            [1, 1, 1, 1, 1, 0],  # q=5 (pad query): 也不看pad key(5)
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
    """【反偷看测试】改写 Suffix token，Prefix 区域（含视觉和指令）所有隐藏状态变化必须为 0！"""
    model = make_model()
    img = torch.randn(1, 3, 64, 64)
    # text_prefix_len = 3 -> [4, 5, 3(<sep>)] 是 prefix, [10, 11, 2] 是 suffix
    ids1 = torch.tensor([[4, 5, 3, 10, 11, 2]], dtype=torch.long)
    ids2 = torch.tensor([[4, 5, 3, 25, 26, 2]], dtype=torch.long)
    p_len = torch.tensor([3], dtype=torch.long)

    _, h1 = model(img, ids1, p_len, return_hidden=True)
    _, h2 = model(img, ids2, p_len, return_hidden=True)

    prefix_total = 64 + 3
    leak = (h2[0, :prefix_total] - h1[0, :prefix_total]).abs().max().item()
    assert leak < 1e-5, f"严重泄密！改动 Suffix 后 Prefix 隐藏状态变了 (diff={leak:.6f})！"


def test_2c_prefix_bidirectional_cross_modal() -> None:
    """【Prefix 双向测试】改写文本指令最后一个词，第 0 个视觉 token 的隐藏状态必须变化！"""
    model = make_model()
    img = torch.randn(1, 3, 64, 64)
    ids1 = torch.tensor([[4, 5, 3, 10, 2, 0]], dtype=torch.long)
    ids2 = torch.tensor([[4, 19, 3, 10, 2, 0]], dtype=torch.long)  # 改了文本 prefix 第 2 个词
    p_len = torch.tensor([3], dtype=torch.long)

    _, h1 = model(img, ids1, p_len, return_hidden=True)
    _, h2 = model(img, ids2, p_len, return_hidden=True)

    vis0_diff = (h2[0, 0] - h1[0, 0]).abs().max().item()
    assert vis0_diff > 1e-4, (
        "改动文本 Prefix 后，第 0 个视觉 token 毫无变化！"
        "你是不是写成了纯 GPT 因果掩码？PaliGemma 的精髓是 Prefix 内部全双向！"
    )


def test_2d_suffix_causal_and_pad_isolation() -> None:
    """【Suffix 因果 + Pad 隔离测试】改写 Suffix 未来词或 Pad 词，前面位置必须完全不受影响！"""
    model = make_model()
    img = torch.randn(1, 3, 64, 64)
    p_len = torch.tensor([3], dtype=torch.long)

    # 1) Suffix 因果：改写下标 4（Suffix 第 2 词），下标 3（Suffix 第 1 词）不能变
    ids1 = torch.tensor([[4, 5, 3, 10, 11, 2]], dtype=torch.long)
    ids2 = torch.tensor([[4, 5, 3, 10, 33, 2]], dtype=torch.long)
    _, h1 = model(img, ids1, p_len, return_hidden=True)
    _, h2 = model(img, ids2, p_len, return_hidden=True)

    suf0_pos = 64 + 3
    suf1_pos = 64 + 4
    assert (h2[0, suf0_pos] - h1[0, suf0_pos]).abs().max().item() < 1e-5, (
        "Suffix 偷看了未来！改写 Suffix 第 2 词导致第 1 词隐藏状态变化！"
    )
    assert (h2[0, suf1_pos] - h1[0, suf1_pos]).abs().max().item() > 1e-4, (
        "Suffix 第 2 词本身应该发生变化！"
    )

    # 2) Pad 隔离：修改 text_embed 中 pad_id=0 的权重，所有非 pad 位置的隐藏状态不能变
    ids_pad = torch.tensor([[4, 5, 3, 10, 2, 0]], dtype=torch.long)
    _, hp1 = model(img, ids_pad, p_len, return_hidden=True)
    with torch.no_grad():
        model.text_embed.weight[0].add_(50.0)
    _, hp2 = model(img, ids_pad, p_len, return_hidden=True)

    non_pad_diff = (hp2[0, : 64 + 5] - hp1[0, : 64 + 5]).abs().max().item()
    assert non_pad_diff < 1e-5, (
        f"Pad 泄露！改动 <pad> embedding 影响了有效 token (diff={non_pad_diff:.6f})！"
    )


# ====================================================================
# Task 3 Tests: Next-Token Shift + -100 Loss Mask
# ====================================================================
def test_3a_exact_loss_alignment_and_sep_boundary() -> None:
    """【经典 off-by-one 抓包】精确比对手动计算的 Cross-Entropy，验证 <sep> 必须预测 Suffix 第 1 词！"""
    torch.manual_seed(7)
    B, N_vis, L_txt, V = 2, 4, 6, 12
    # 样本 0: prefix=[5, 6, 3(<sep>)] (P=3), suffix=[8, 2(<eos>), 0(<pad>)]
    # 样本 1: prefix=[5, 3(<sep>)]    (P=2), suffix=[9, 10, 2(<eos>), 0(<pad>)]
    input_ids = torch.tensor(
        [
            [5, 6, 3, 8, 2, 0],
            [5, 3, 9, 10, 2, 0],
        ],
        dtype=torch.long,
    )
    text_prefix_lens = torch.tensor([3, 2], dtype=torch.long)
    logits = torch.randn(B, N_vis + L_txt, V, requires_grad=True)

    got = compute_vlm_loss(logits, input_ids, N_vis, text_prefix_lens, pad_id=0)
    assert got.dim() == 0, f"Loss 必须是标量，实际 shape={tuple(got.shape)}"

    # 手工列出应当参与 Loss 的 (batch_idx, logit_pos, target_token_id):
    # 样本 0 (N_vis=4, P=3):
    #   logit pos 4+2=6 (<sep>) -> 预测 input_ids[0, 3]=8
    #   logit pos 4+3=7 (8)     -> 预测 input_ids[0, 4]=2 (<eos>)
    #   (input_ids[0, 5]=0 是 pad，不算)
    # 样本 1 (N_vis=4, P=2):
    #   logit pos 4+1=5 (<sep>) -> 预测 input_ids[1, 2]=9
    #   logit pos 4+2=6 (9)     -> 预测 input_ids[1, 3]=10
    #   logit pos 4+3=7 (10)    -> 预测 input_ids[1, 4]=2 (<eos>)
    pairs = [
        (0, 6, 8),
        (0, 7, 2),
        (1, 5, 9),
        (1, 6, 10),
        (1, 7, 2),
    ]
    manual_losses = [
        F.cross_entropy(logits[b, pos].unsqueeze(0), torch.tensor([tgt]))
        for b, pos, tgt in pairs
    ]
    expected = torch.stack(manual_losses).mean()

    assert torch.allclose(got, expected, atol=1e-5), (
        f"Loss 数值不匹配！你的输出={got.item():.6f}，精确真值={expected.item():.6f}\n"
        "常见错因：(1) 忘记 shift-by-1；(2) 把 <sep> 预测 Suffix 第 1 词也给 mask 掉了；"
        "(3) 没把 Prefix 或 <pad> 设为 -100。"
    )

    # 进一步检查梯度：只有那 5 个 logit 位置应该有非零梯度！
    got.backward()
    grad_norm = logits.grad.abs().sum(dim=-1)  # (B, T)
    active_set = {(b, pos) for b, pos, _ in pairs}
    for b in range(B):
        for pos in range(N_vis + L_txt):
            g = grad_norm[b, pos].item()
            if (b, pos) in active_set:
                assert g > 1e-6, f"位置 (b={b}, pos={pos}) 应该参与 Loss，但梯度为 0！"
            else:
                assert g < 1e-7, (
                    f"位置 (b={b}, pos={pos}) 不应参与 Loss（属于视觉/Prefix/Pad），但梯度非零 ({g:.6f})！"
                )


def test_3b_end_to_end_forward_backward() -> None:
    """【全链路冒烟测试】验证 3 个 TODO 拼起来能跑通完整 Forward + Loss + Backward！"""
    model = make_model()
    model.train()
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor(
        [
            [4, 5, 3, 10, 11, 2, 0, 0],
            [4, 3, 12, 2, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    p_lens = torch.tensor([3, 2], dtype=torch.long)

    logits = model(imgs, ids, p_lens)
    loss = compute_vlm_loss(logits, ids, model.cfg.num_vis_tokens, p_lens, pad_id=0)
    assert torch.isfinite(loss), f"Loss 出现 NaN/Inf: {loss}"
    loss.backward()
    assert model.lm_head.weight.grad is not None
    assert model.vision_encoder.patch_proj.weight.grad is not None


def main() -> None:
    tests = [
        ("TODO 1A | Patchify 形状与空间顺序", test_1a_patchify_shape_and_spatial_order),
        ("TODO 1B | 多模态拼接顺序与梯度回传", test_1b_multimodal_concat_order_and_grad),
        ("TODO 2A | Attention Mask 真值表核对", test_2a_mask_truth_table),
        ("TODO 2B | 反偷看测试 (Suffix -> Prefix 零泄露)", test_2b_no_suffix_to_prefix_leakage),
        ("TODO 2C | Prefix 双向测试 (指令 -> 视觉可见)", test_2c_prefix_bidirectional_cross_modal),
        ("TODO 2D | Suffix 因果 + Pad 隔离测试", test_2d_suffix_causal_and_pad_isolation),
        ("TODO 3A | Loss Shift & <sep> 边界精确核对", test_3a_exact_loss_alignment_and_sep_boundary),
        ("TODO 3B | 端到端 Forward + Loss + Backward", test_3b_end_to_end_forward_backward),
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

    print(f"\n总计: {passed}/{len(tests)} 通过")
    sys.exit(0 if passed == len(tests) else 1)


if __name__ == "__main__":
    main()
