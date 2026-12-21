"""Stage 2 训练脚本：π0 / π0.5 联合双 Loss 后训练（搬砖层：已完整实现）。

当你通过 `python test_stage2.py` 全部 9 项单测后，直接运行：
    & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\stage2_train.py --epochs 35
可选加 `--init-stage1 checkpoints/mini_paligemma.pt` 复现真实 π0.5“先加载 Stage 1 预训练左侧权重，再做 Stage 2 后训练”！
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from stage2_pi05 import MiniPi05, MiniPi05Config, compute_pi05_loss, sample_actions_flow_matching
from tokenizer import MiniTokenizer


def try_load_stage1_weights(model: MiniPi05, ckpt_path: str) -> None:
    """将 Stage 1 预训练的左侧视觉编码器 + 多模态投影 + 词表权重迁移到 Stage 2 左侧 VLM。"""
    path = Path(ckpt_path)
    if not path.exists():
        print(f"[WARN] 未找到 Stage 1 权重 {path}，将从零联合训练。")
        return
    sd1 = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    sd2 = model.state_dict()
    copied = 0
    for k, v in sd1.items():
        target_k = k
        if k == "llm_pos_embed":
            target_k = "vlm_pos_embed"
        elif k.startswith("llm_norm."):
            target_k = k.replace("llm_norm.", "vlm_norm.")
        elif k.startswith("llm_blocks."):
            # 映射到双专家块左侧权重
            target_k = (
                k.replace("llm_blocks.", "blocks.")
                .replace(".norm1.", ".vlm_norm1.")
                .replace(".attn.qkv.", ".vlm_qkv.")
                .replace(".attn.out_proj.", ".vlm_out_proj.")
                .replace(".norm2.", ".vlm_norm2.")
                .replace(".mlp.", ".vlm_mlp.")
            )
        if target_k in sd2 and sd2[target_k].shape == v.shape:
            sd2[target_k] = v.clone()
            copied += 1
    model.load_state_dict(sd2)
    print(f"[OK] 成功从 Stage 1 迁移 {copied} 个左侧 VLM 权重张量！（右侧 Action Expert 随机初始化）")


@torch.no_grad()
def evaluate_stage2(
    model: MiniPi05,
    loader: DataLoader,
    device: torch.device,
    pad_id: int,
    alpha: float,
) -> tuple[float, float, float]:
    model.eval()
    tot_ce, tot_fm, n_b = 0.0, 0.0, 0
    action_mae = 0.0
    mae_batches = 0
    for i, (imgs, ids, p_lens, acts) in enumerate(loader):
        imgs, ids, p_lens, acts = imgs.to(device), ids.to(device), p_lens.to(device), acts.to(device)
        _, ce, fm = compute_pi05_loss(model, imgs, ids, p_lens, acts, alpha=alpha, pad_id=pad_id)
        tot_ce += float(ce.item())
        tot_fm += float(fm.item())
        n_b += 1
        if i < 2:  # 抽前 2 个 batch 跑真实 10 步去噪测动作 MAE
            pred_a = sample_actions_flow_matching(model, imgs, ids, p_lens, num_steps=10)
            action_mae += float((pred_a - acts).abs().mean().item())
            mae_batches += 1
    return tot_ce / max(1, n_b), tot_fm / max(1, n_b), action_mae / max(1, mae_batches)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Stage 2 Mini-π0.5（左 VLM + 右 Flow Matching Action Expert）")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--init-stage1", type=str, default="", help="可选：Stage 1 预训练权重路径")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=2.0, help="公式 (1) 右侧 Flow Matching Loss 权重")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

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

    n_all = sum(p.numel() for p in model.parameters())
    n_act = sum(p.numel() for name, p in model.named_parameters() if "act" in name or "action" in name)
    print(f"[INFO] Mini-π0.5 总参数: {n_all/1e6:.3f}M (其中右侧 Action Expert: {n_act/1e6:.3f}M)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_ce, tr_fm = 0.0, 0.0
        for imgs, ids, p_lens, acts in train_loader:
            imgs, ids, p_lens, acts = imgs.to(device), ids.to(device), p_lens.to(device), acts.to(device)
            optimizer.zero_grad()
            total_loss, ce_loss, fm_loss = compute_pi05_loss(
                model, imgs, ids, p_lens, acts, alpha=args.alpha, pad_id=tok.pad_id
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_ce += float(ce_loss.item())
            tr_fm += float(fm_loss.item())
        scheduler.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            v_ce, v_fm, v_mae = evaluate_stage2(model, val_loader, device, tok.pad_id, args.alpha)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"tr_ce={tr_ce/len(train_loader):.4f} tr_fm={tr_fm/len(train_loader):.4f} | "
                f"val_ce={v_ce:.4f} val_fm={v_fm:.4f} | 10-step MAE={v_mae:.4f} | {time.time()-t0:.1f}s"
            )

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "stage2_pi05.pt"
    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_path)
    print(f"[OK] Stage 2 权重已保存至: {ckpt_path.resolve()}")


if __name__ == "__main__":
    main()
