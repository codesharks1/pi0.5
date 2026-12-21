"""Stage 2 严苛审稿人自测套件（搬砖层：共 9 项防作弊单测）。

专门抓 π0 / π0.5 实现中最致命的 5 类隐蔽 Bug：
- TODO 1: 3 段掩码错位、VLM 偷看右侧动作、动作块错写成因果（漏掉内部双向）、Pad 泄露
- TODO 2: 左右非对称宽度 (d_vlm vs d_act) 拼接出错、Action Expert 权重偷懒没吃梯度、动作改动污染左脑输出
- TODO 3: Flow Matching 插值系数写反、速度场目标 (ω - a) 写错、α=0 退化不对
- TODO 4: 10 步去噪 Euler 积分把减号写成加号（结果飞到 2ω - a，立刻红字抓包！）

运行方式：
    & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\test_stage2.py
"""

from __future__ import annotations

import sys
import traceback

import torch
import torch.nn.functional as F

from model import compute_vlm_loss
from stage2_pi05 import (
    MiniPi05,
    MiniPi05Config,
    build_pi05_joint_attention_mask,
    compute_pi05_loss,
    sample_actions_flow_matching,
)


def make_small_pi05(seed: int = 0) -> MiniPi05:
    torch.manual_seed(seed)
    cfg = MiniPi05Config(
        img_size=64,
        patch_size=8,
        d_vlm=32,
        d_act=16,  # 故意设成非对称宽度（32 vs 16），逼出硬编码维度 Bug！
        n_heads=4,
        head_dim=8,  # attn_dim = 32
        vision_layers=1,
        num_layers=2,
        vocab_size=50,
        pad_id=0,
        action_dim=3,
        chunk_size=4,
    )
    m = MiniPi05(cfg)
    m.eval()
    return m


# ====================================================================
# TODO 1 Tests: 3 段协同 Attention Mask
# ====================================================================
def test_1a_joint_mask_truth_table() -> None:
    """小矩阵精确核对：vlm_len=5 (A=2, B=3含1个pad), act_len=2 -> 总长 T=7。"""
    prefix_lens = torch.tensor([2], dtype=torch.long)
    # 位置 0,1 = A(Prefix); 2,3 = B(有效Suffix); 4 = B(<pad>); 5,6 = C(Actions)
    vlm_pad_mask = torch.tensor([[False, False, False, False, True]], dtype=torch.bool)
    mask = build_pi05_joint_attention_mask(prefix_lens, vlm_len=5, act_len=2, vlm_pad_mask=vlm_pad_mask)

    assert mask.shape == (1, 1, 7, 7), f"期望 (1, 1, 7, 7)，实际 {tuple(mask.shape)}"
    assert mask.dtype == torch.bool, f"期望 bool，实际 {mask.dtype}"

    expected = torch.tensor(
        [
            # 0  1 | 2  3  4(pad) | 5  6 (act)
            [1, 1, 0, 0, 0, 0, 0],  # q=0 (A): 仅看A，绝不看B/C
            [1, 1, 0, 0, 0, 0, 0],  # q=1 (A)
            [1, 1, 1, 0, 0, 0, 0],  # q=2 (B): 看A + B因果，绝不看C
            [1, 1, 1, 1, 0, 0, 0],  # q=3 (B)
            [1, 1, 1, 1, 0, 0, 0],  # q=4 (B pad): 也不看pad(4)和C
            [1, 1, 1, 1, 0, 1, 1],  # q=5 (C): 看全A + 有效B(跳过pad 4) + C内部全双向！
            [1, 1, 1, 1, 0, 1, 1],  # q=6 (C)
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask[0, 0], expected), (
        f"3 段协同掩码不匹配！\n你的输出:\n{mask[0, 0].int()}\n期望:\n{expected.int()}"
    )


def test_1b_joint_mask_act_len_zero_mode() -> None:
    """验证 act_len=0（纯左脑生成子任务模式）时退化为标准 PaliGemma 2D 掩码。"""
    prefix_lens = torch.tensor([3], dtype=torch.long)
    vlm_pad_mask = torch.tensor([[False, False, False, False, True]], dtype=torch.bool)
    mask = build_pi05_joint_attention_mask(prefix_lens, vlm_len=5, act_len=0, vlm_pad_mask=vlm_pad_mask)
    assert mask.shape == (1, 1, 5, 5), f"act_len=0 时应返回 (1, 1, 5, 5)，实际 {tuple(mask.shape)}"
    assert mask[0, 0, 0, 2].item() is True and mask[0, 0, 0, 3].item() is False
    assert mask[0, 0, 3, 4].item() is False


# ====================================================================
# TODO 2 Tests: 双专家逐层协同注意力 JointExpertBlock
# ====================================================================
def test_2a_asymmetric_dual_expert_shapes_and_none_mode() -> None:
    """检查非对称宽度 (d_vlm=32 vs d_act=16) 的联合前向与纯左脑模式 (x_act=None)。"""
    m = make_small_pi05()
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 8, 2, 0], [4, 3, 9, 10, 2, 0]], dtype=torch.long)
    p_lens = torch.tensor([3, 2], dtype=torch.long)
    noisy_act = torch.randn(2, 4, 3)
    tau = torch.tensor([[[0.3]], [[0.7]]])

    logits, pred_v = m(imgs, ids, p_lens, noisy_actions=noisy_act, tau=tau)
    assert logits.shape == (2, 64 + 6, 50), f"vlm_logits 形状错误: {tuple(logits.shape)}"
    assert pred_v is not None and pred_v.shape == (2, 4, 3), f"pred_v 形状错误: {None if pred_v is None else tuple(pred_v.shape)}"

    # 纯左侧模式 (noisy_actions=None)
    logits_only, pred_none = m(imgs, ids, p_lens, noisy_actions=None, tau=None)
    assert logits_only.shape == (2, 64 + 6, 50)
    assert pred_none is None, "noisy_actions=None 时 pred_v 应为 None！"


def test_2b_action_zero_leak_to_vlm_and_bidirectional_actions() -> None:
    """【防泄密 + 动作块双向】
    1. 剧烈改写右侧 noisy_actions，左侧 vlm_logits 变化必须严格为 0！
    2. 改写动作块最后一个动作 noisy_actions[:, -1]，动作块第 0 个预测 pred_v[:, 0] 必须变化（证明动作块内部双向）！
    """
    m = make_small_pi05()
    imgs = torch.randn(1, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 8, 2, 0]], dtype=torch.long)
    p_lens = torch.tensor([3], dtype=torch.long)
    tau = torch.tensor([[[0.5]]])

    act1 = torch.randn(1, 4, 3)
    act2 = act1.clone()
    act2[0, -1] += 20.0  # 只剧烈改动最后一个动作

    logits1, v1 = m(imgs, ids, p_lens, noisy_actions=act1, tau=tau)
    logits2, v2 = m(imgs, ids, p_lens, noisy_actions=act2, tau=tau)

    vlm_leak = (logits2 - logits1).abs().max().item()
    assert vlm_leak < 1e-5, f"左脑偷看了右脑加噪动作！logits 变化={vlm_leak:.6f}"

    act0_diff = (v2[0, 0] - v1[0, 0]).abs().max().item()
    assert act0_diff > 1e-4, (
        "改动动作块最后一步后，第 0 步动作输出毫无变化！动作块内部必须双向互看，不能写成因果！"
    )


def test_2c_both_experts_receive_gradients() -> None:
    """确认左侧 VLM 权重与右侧 Action Expert 权重均独立参与计算并收到梯度。"""
    m = make_small_pi05()
    m.train()
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 8, 2, 0], [4, 3, 9, 10, 2, 0]], dtype=torch.long)
    p_lens = torch.tensor([3, 2], dtype=torch.long)
    act = torch.randn(2, 4, 3)
    tau = torch.rand(2, 1, 1)

    logits, pred_v = m(imgs, ids, p_lens, noisy_actions=act, tau=tau)
    loss = logits.pow(2).mean() + pred_v.pow(2).mean()
    loss.backward()

    blk0 = m.blocks[0]
    assert blk0.vlm_qkv.weight.grad is not None and blk0.vlm_mlp.w_up.weight.grad is not None, "左侧 VLM 权重无梯度！"
    assert blk0.act_qkv.weight.grad is not None and blk0.act_mlp.w_up.weight.grad is not None, "右侧 Action Expert 权重无梯度！"


# ====================================================================
# TODO 3 Tests: Flow Matching + π0.5 公式 (1) 双 Loss
# ====================================================================
def test_3a_exact_flow_matching_and_combined_loss() -> None:
    """传入确定性 tau 与 noise，精确比对插值公式、目标速度 (ω - a) 与双 Loss 加权和。"""
    m = make_small_pi05()
    m.train()
    torch.manual_seed(42)
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 8, 2, 0], [4, 3, 9, 10, 2, 0]], dtype=torch.long)
    p_lens = torch.tensor([3, 2], dtype=torch.long)
    gt_actions = torch.randn(2, 4, 3)
    tau = torch.tensor([[[0.25]], [[0.75]]])
    noise = torch.randn(2, 4, 3)

    total, ce, fm = compute_pi05_loss(
        m, imgs, ids, p_lens, gt_actions, alpha=2.5, pad_id=0, tau=tau, noise=noise
    )

    # 手工计算精确期望值
    expected_noisy = tau * gt_actions + (1.0 - tau) * noise
    expected_target_v = noise - gt_actions
    logits_ref, pred_v_ref = m(imgs, ids, p_lens, noisy_actions=expected_noisy, tau=tau)
    ce_ref = compute_vlm_loss(logits_ref, ids, m.cfg.num_vis_tokens, p_lens, pad_id=0)
    fm_ref = F.mse_loss(pred_v_ref, expected_target_v)
    total_ref = ce_ref + 2.5 * fm_ref

    assert torch.allclose(ce, ce_ref, atol=1e-5), f"ce_loss 不匹配: {ce.item():.6f} vs {ce_ref.item():.6f}"
    assert torch.allclose(fm, fm_ref, atol=1e-5), (
        f"fm_loss 不匹配: {fm.item():.6f} vs {fm_ref.item():.6f}\n"
        "请核对：(1) a^τ = τ*a + (1-τ)*ω；(2) 目标速度 u = ω - a（不是 a - ω）。"
    )
    assert torch.allclose(total, total_ref, atol=1e-5), "total_loss != ce_loss + alpha * fm_loss！"


def test_3b_alpha_zero_equals_stage1_pretraining() -> None:
    """验证 π0.5 论文里的核心开关：α = 0 时 total_loss 严格等于 ce_loss。"""
    m = make_small_pi05()
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 8, 2, 0], [4, 3, 9, 10, 2, 0]], dtype=torch.long)
    p_lens = torch.tensor([3, 2], dtype=torch.long)
    gt_actions = torch.randn(2, 4, 3)
    total, ce, fm = compute_pi05_loss(m, imgs, ids, p_lens, gt_actions, alpha=0.0, pad_id=0)
    assert torch.allclose(total, ce, atol=1e-6), "α=0 时 total_loss 必须严格等于 ce_loss！"
    assert torch.isfinite(fm)


# ====================================================================
# TODO 4 Tests: 10 步 Euler 去噪积分（专抓正负号写反！）
# ====================================================================
def test_4a_euler_denoising_sign_and_convergence() -> None:
    """【符号反了立刻抓包】
    用完美预测速度场 v_θ ≡ (ω - a*) 的假模型，检验你的 10 步积分是否精确收敛到真动作 a*！
    如果你把减号写成加号，结果会飞到 2ω - a*，瞬间报错！
    """
    torch.manual_seed(99)
    B, H, D = 2, 4, 3
    a_star = torch.tensor(
        [
            [[0.5, -0.3, 1.0], [0.4, -0.2, 1.0], [0.1, 0.0, 1.0], [0.0, 0.0, -1.0]],
            [[-0.6, 0.7, -1.0], [-0.4, 0.5, -1.0], [-0.1, 0.2, 1.0], [0.0, 0.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    init_noise = torch.randn(B, H, D)
    true_v = init_noise - a_star  # 完美模型应预测的常速度场 u = ω - a*

    class PerfectOracleModel:
        def __init__(self) -> None:
            self.cfg = MiniPi05Config(chunk_size=H, action_dim=D)
            self.seen_taus: list[float] = []

        def __call__(self, images, input_ids, text_prefix_lens, noisy_actions=None, tau=None):
            assert noisy_actions is not None and tau is not None
            self.seen_taus.append(float(tau.reshape(-1)[0].item()))
            return None, true_v.to(noisy_actions.device)

    oracle = PerfectOracleModel()
    imgs = torch.zeros(B, 3, 64, 64)
    ids = torch.zeros(B, 6, dtype=torch.long)
    p_lens = torch.tensor([3, 3], dtype=torch.long)

    pred_a = sample_actions_flow_matching(
        oracle, imgs, ids, p_lens, num_steps=10, init_noise=init_noise.clone()
    )
    assert pred_a.shape == (B, H, D), f"输出形状错误: {tuple(pred_a.shape)}"
    assert len(oracle.seen_taus) == 10, f"num_steps=10 应调用模型 10 次，实际调用 {len(oracle.seen_taus)} 次"
    err = (pred_a - a_star).abs().max().item()
    assert err < 1e-5, (
        f"10 步去噪未能收敛到真动作 a* (max_err={err:.6f})！\n"
        "99% 的原因：更新公式正负号写反了（+ dt * v 飞去了 2ω - a*），或者步长 dt 算错！"
    )


def test_4b_real_model_sampling_smoke() -> None:
    """端到端跑一遍真实 MiniPi05 模型的 10 步采样，确认无维度/设备报错。"""
    m = make_small_pi05()
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 8, 2, 0], [4, 3, 9, 10, 2, 0]], dtype=torch.long)
    p_lens = torch.tensor([3, 2], dtype=torch.long)
    out = sample_actions_flow_matching(m, imgs, ids, p_lens, num_steps=5)
    assert out.shape == (2, 4, 3) and torch.isfinite(out).all()


def main() -> None:
    tests = [
        ("TODO 1A | 3 段协同 Mask 真值表核对", test_1a_joint_mask_truth_table),
        ("TODO 1B | 纯左脑模式 (act_len=0) 兼容", test_1b_joint_mask_act_len_zero_mode),
        ("TODO 2A | 非对称双专家前向形状与 None 模式", test_2a_asymmetric_dual_expert_shapes_and_none_mode),
        ("TODO 2B | 左脑零泄密 + 动作块内部全双向", test_2b_action_zero_leak_to_vlm_and_bidirectional_actions),
        ("TODO 2C | 左右双专家独立梯度回传", test_2c_both_experts_receive_gradients),
        ("TODO 3A | Flow Matching 插值 & 公式 (1) 精确核对", test_3a_exact_flow_matching_and_combined_loss),
        ("TODO 3B | 开关验证 (α=0 退化为 Stage 1)", test_3b_alpha_zero_equals_stage1_pretraining),
        ("TODO 4A | 10 步 Euler 积分收敛（抓正负号坑）", test_4a_euler_denoising_sign_and_convergence),
        ("TODO 4B | 真实 MiniPi05 采样端到端冒烟", test_4b_real_model_sampling_smoke),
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

    print(f"\nStage 2 总计: {passed}/{len(tests)} 通过")
    sys.exit(0 if passed == len(tests) else 1)


if __name__ == "__main__":
    main()
