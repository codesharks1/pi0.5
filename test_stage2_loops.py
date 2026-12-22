"""Stage 2.5 (L2 外循环与消融对照) 防作弊单元测试。

运行方式：
    & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\test_stage2_loops.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from model import compute_vlm_loss
from stage2_ex_loops import (
    compute_mse_action_loss,
    my_generate_subtask,
    my_run_closed_loop_episode,
    train_one_epoch,
)
from stage2_pi05 import MiniPi05, MiniPi05Config
from tokenizer import MiniTokenizer


def _make_tiny_model(seed: int = 7) -> MiniPi05:
    torch.manual_seed(seed)
    cfg = MiniPi05Config(
        img_size=64,
        patch_size=8,
        d_vlm=32,
        d_act=16,
        n_heads=2,
        head_dim=16,
        vision_layers=1,
        num_layers=1,
        ffn_mult=2,
        vocab_size=64,
        pad_id=0,
        action_dim=3,
        chunk_size=8,
    )
    return MiniPi05(cfg)


def test_a1_mse_loss_exact_formula() -> None:
    """检查 TODO A1: 零输入 + 零 tau 一步前向 + 精确 MSE & CE 组合 + 返回顺序。"""
    m = _make_tiny_model(11)
    m.eval()
    B, L = 2, 12
    imgs = torch.randn(B, 3, 64, 64)
    ids = torch.randint(4, 30, (B, L))
    ids[0, -3:] = 0
    p_lens = torch.tensor([5, 6], dtype=torch.long)
    gt_acts = torch.randn(B, 8, 3)

    tot, ce, act = compute_mse_action_loss(m, imgs, ids, p_lens, gt_acts, alpha=3.5, pad_id=0)

    # 精确对照真值
    z_a = torch.zeros_like(gt_acts)
    z_t = torch.zeros((B, 1, 1), dtype=torch.float32)
    logits, pred_a = m(imgs, ids, p_lens, noisy_actions=z_a, tau=z_t)
    exp_ce = compute_vlm_loss(logits, ids, m.cfg.num_vis_tokens, p_lens, pad_id=0)
    exp_act = F.mse_loss(pred_a, gt_acts)
    exp_tot = exp_ce + 3.5 * exp_act

    assert torch.allclose(ce, exp_ce, atol=1e-5), f"ce_loss 不匹配: {ce.item():.5f} vs {exp_ce.item():.5f}（检查返回顺序！）"
    assert torch.allclose(act, exp_act, atol=1e-5), f"act_loss 不匹配: {act.item():.5f} vs {exp_act.item():.5f}"
    assert torch.allclose(tot, exp_tot, atol=1e-5), f"total_loss 不匹配: {tot.item():.5f} vs {exp_tot.item():.5f}"


def test_a1_mse_loss_determinism_and_grad() -> None:
    """检查 TODO A1: 无随机采样（两次调用结果严格一致），且左右双专家均有梯度。"""
    m = _make_tiny_model(12)
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.randint(4, 30, (2, 10))
    p_lens = torch.tensor([4, 4], dtype=torch.long)
    gt_acts = torch.randn(2, 8, 3)

    t1, _, _ = compute_mse_action_loss(m, imgs, ids, p_lens, gt_acts, alpha=2.0)
    t2, _, _ = compute_mse_action_loss(m, imgs, ids, p_lens, gt_acts, alpha=2.0)
    assert torch.allclose(t1, t2, atol=1e-6), "MSE 基线不应引入随机噪声，两次前向结果应完全一致！"

    m.zero_grad()
    t1.backward()
    assert m.action_out_proj.weight.grad is not None and m.action_out_proj.weight.grad.abs().sum() > 0, "右侧动作头无梯度！"
    assert m.lm_head.weight.grad is not None and m.lm_head.weight.grad.abs().sum() > 0, "左侧语言头无梯度！"


def test_a2_train_one_epoch_updates_weights_and_zero_grad() -> None:
    """检查 TODO A2: 真实更新参数、支持 fm 与 mse 两种模式、非法模式报错、正确切换 train 模式。"""
    for mode in ("fm", "mse"):
        m = _make_tiny_model(21)
        m.eval()  # 故意先切到 eval，验证 train_one_epoch 内部必须切回 train()！
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        ds = TensorDataset(
            torch.randn(4, 3, 64, 64),
            torch.randint(4, 30, (4, 10)),
            torch.tensor([4, 5, 4, 5], dtype=torch.long),
            torch.randn(4, 8, 3),
        )
        loader = DataLoader(ds, batch_size=2, shuffle=False)

        before_vlm = m.lm_head.weight.detach().clone()
        before_act = m.action_out_proj.weight.detach().clone()

        avg_ce, avg_act = train_one_epoch(m, loader, opt, torch.device("cpu"), pad_id=0, alpha=2.0, mode=mode)

        assert m.training, f"mode={mode}: train_one_epoch 忘记调用 model.train()！"
        assert isinstance(avg_ce, float) and isinstance(avg_act, float), "返回的两个平均 loss 必须是 Python float！"
        assert avg_ce > 0 and avg_act > 0, f"loss 异常: ce={avg_ce}, act={avg_act}"
        assert not torch.allclose(before_vlm, m.lm_head.weight), f"mode={mode}: 左侧权重未更新！"
        assert not torch.allclose(before_act, m.action_out_proj.weight), f"mode={mode}: 右侧权重未更新！"

    # 额外检查：不漏写 optimizer.zero_grad()（给权重先塞一个极大脏梯度，看会不会污染 step）
    m_bad = _make_tiny_model(22)
    opt_bad = torch.optim.SGD(m_bad.parameters(), lr=1.0)
    for p in m_bad.parameters():
        p.grad = torch.full_like(p, 1e6)
    ds = TensorDataset(
        torch.randn(2, 3, 64, 64),
        torch.randint(4, 30, (2, 10)),
        torch.tensor([4, 4], dtype=torch.long),
        torch.randn(2, 8, 3),
    )
    before = m_bad.action_out_proj.weight.detach().clone()
    train_one_epoch(m_bad, DataLoader(ds, batch_size=2), opt_bad, torch.device("cpu"), mode="mse", max_grad_norm=1.0)
    delta = (m_bad.action_out_proj.weight - before).norm().item()
    assert delta <= 2.0, f"参数单步变化过大 ({delta:.1f})，疑似漏写 optimizer.zero_grad() 或 clip_grad_norm_！"

    # 检查非法 mode 抛出 ValueError
    raised = False
    try:
        train_one_epoch(m_bad, DataLoader(ds, batch_size=2), opt_bad, torch.device("cpu"), mode="invalid_xyz")
    except ValueError:
        raised = True
    assert raised, "传入非法 mode 时应抛出 ValueError！"


def test_b1_generate_subtask_matches_reference_and_stops_at_eos() -> None:
    """检查 TODO B1: 确定性假模型精确验证自回归拼接、遇 eos 立刻停止且不包含 eos、不修改原 prefix_ids。"""

    class FakeAutoregressiveModel(nn.Module):
        def __init__(self, script_tokens: list[int]) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.script = script_tokens
            self.seen_lens: list[int] = []
            self.seen_p_lens: list[int] = []

        def forward(self, images, input_ids, text_prefix_lens, noisy_actions=None, tau=None):
            assert noisy_actions is None and tau is None, "左侧自回归解码必须传 noisy_actions=None, tau=None！"
            assert images.dim() == 4 and images.shape[0] == 1, f"image 应为 4 维 (1,3,64,64)，实际 {images.shape}"
            self.seen_lens.append(input_ids.shape[1])
            self.seen_p_lens.append(int(text_prefix_lens[0].item()))
            step_idx = len(self.seen_lens) - 1
            next_tok = self.script[min(step_idx, len(self.script) - 1)]
            logits = torch.full((1, 64 + input_ids.shape[1], 64), -10.0, device=input_ids.device)
            logits[0, -1, next_tok] = 10.0
            return logits, None

    eos_id = 2
    fake = FakeAutoregressiveModel([11, 22, 33, eos_id, 44])
    prefix = [5, 6, 7, 1]
    prefix_copy = list(prefix)
    img3d = torch.zeros(3, 64, 64)  # 故意传 3 维，测试自动 unsqueeze(0)

    out = my_generate_subtask(fake, img3d, prefix, eos_id=eos_id, max_new_tokens=6)
    assert out == [11, 22, 33], f"期望生成 [11, 22, 33]（不含 eos），实际 {out}"
    assert prefix == prefix_copy, "禁止原地修改调用方传入的 prefix_ids 列表！"
    assert fake.seen_lens == [4, 5, 6, 7], f"每步序列长度应递增 [4,5,6,7]，实际 {fake.seen_lens}"
    assert all(p == 4 for p in fake.seen_p_lens), f"text_prefix_lens 在解码过程中应始终为 4，实际 {fake.seen_p_lens}"

    # 与真实 MiniPi05.generate_subtask 逐 token 核对
    m = _make_tiny_model(31)
    tok = MiniTokenizer()
    img = torch.randn(3, 64, 64)
    p_ids = tok.encode_prefix_for_infer("hl clean table state <loc05> <loc05> open")
    ref = m.generate_subtask(img, p_ids, eos_id=tok.eos_id, max_new_tokens=5)
    got = my_generate_subtask(m, img, p_ids, eos_id=tok.eos_id, max_new_tokens=5)
    assert got == ref, f"与参考 generate_subtask 不一致: got={got} vs ref={ref}"


def test_b2_closed_loop_rollout_fm_and_mse_smoke() -> None:
    """检查 TODO B2: 两种模式端到端闭环运行、正确计步、录帧数量与 max_steps 约束。"""
    m = _make_tiny_model(41)
    tok = MiniTokenizer()
    device = torch.device("cpu")

    for mode in ("fm", "mse"):
        ok, steps, frames = my_run_closed_loop_episode(
            m,
            tok,
            device,
            seed=1234,
            mode=mode,
            exec_horizon=4,
            num_denoise_steps=2,
            max_steps=10,
            record=True,
        )
        assert isinstance(ok, bool), f"mode={mode}: 第 1 个返回值应为 bool"
        assert 1 <= steps <= 10, f"mode={mode}: steps={steps} 超出 max_steps=10 范围！"
        assert len(frames) >= steps, f"mode={mode}: record=True 时应至少记录 {steps} 帧，实际 {len(frames)}"

    # 验证非法 mode 报错
    raised = False
    try:
        my_run_closed_loop_episode(m, tok, device, seed=1234, mode="bad_mode", max_steps=4)
    except ValueError:
        raised = True
    assert raised, "传入非法 mode 时应抛出 ValueError！"


def main() -> None:
    tests = [
        ("TODO A1-a | Direct MSE Loss 精确公式与返回顺序", test_a1_mse_loss_exact_formula),
        ("TODO A1-b | Direct MSE 确定性与双专家梯度", test_a1_mse_loss_determinism_and_grad),
        ("TODO A2   | 训练外循环 (FM/MSE 更新 + zero_grad + 裁剪)", test_a2_train_one_epoch_updates_weights_and_zero_grad),
        ("TODO B1   | 左侧 VLM 自回归解码 (遇 EOS 停 + 对齐参考)", test_b1_generate_subtask_matches_reference_and_stops_at_eos),
        ("TODO B2   | 两阶段滚动闭环推理 (FM/MSE 端到端冒烟)", test_b2_closed_loop_rollout_fm_and_mse_smoke),
    ]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except NotImplementedError as e:
            print(f"[TODO] {name} -> {e}")
        except Exception as e:
            print(f"[FAIL] {name}\n       {type(e).__name__}: {e}")
    print(f"\nStage 2.5 外循环验收总计: {passed}/{len(tests)} 通过")
    if passed == len(tests):
        print("🎉 恭喜通关 Stage 2.5！你已经能独立手写 VLA 的核心模型 + 训练外循环 + 分层闭环推理了！")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
