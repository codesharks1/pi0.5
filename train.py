"""Mini-PaliGemma + π0.5 左半边 训练脚本（搬砖层：已完整实现）。

当你通过 `python test_homework.py` 全部 8 项测试后，直接运行：
    python train.py --epochs 25
在 RTX 4070 上约 1~2 分钟即可完成 4 合一多任务训练并保存权重。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from model import MiniPaliGemma, MiniPaliGemmaConfig, compute_vlm_loss
from tokenizer import MiniTokenizer


@torch.no_grad()
def evaluate(
    model: MiniPaliGemma,
    loader: DataLoader,
    device: torch.device,
    pad_id: int,
) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    task_names = {0: "WD", 1: "BBox", 2: "HL", 3: "LL"}
    correct = {k: 0 for k in range(4)}
    total = {k: 0 for k in range(4)}

    N_vis = model.cfg.num_vis_tokens
    for imgs, ids, p_lens, t_ids in loader:
        imgs = imgs.to(device)
        ids = ids.to(device)
        p_lens = p_lens.to(device)
        logits = model(imgs, ids, p_lens)
        loss = compute_vlm_loss(logits, ids, N_vis, p_lens, pad_id=pad_id)
        total_loss += float(loss.item())
        total_batches += 1

        # 逐样本检查 Suffix 完整精确匹配率 (exact match)
        preds = logits[:, N_vis - 1 : -1].argmax(dim=-1)  # 对应预测 input_ids[:, 0:]
        for b in range(imgs.size(0)):
            p = int(p_lens[b].item())
            tid = int(t_ids[b].item())
            gt_suf = ids[b, p:]
            valid = gt_suf != pad_id
            pred_suf = preds[b, p:]
            if valid.any() and torch.equal(pred_suf[valid], gt_suf[valid]):
                correct[tid] += 1
            total[tid] += 1

    accs = {
        task_names[k]: (correct[k] / total[k] if total[k] > 0 else 0.0)
        for k in range(4)
    }
    return total_loss / max(1, total_batches), accs


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Mini-PaliGemma 4 合一模型")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    data_dir = Path(args.data_dir)
    train_d = torch.load(data_dir / "train_tensors.pt", weights_only=True)
    val_d = torch.load(data_dir / "val_tensors.pt", weights_only=True)

    train_ds = TensorDataset(
        train_d["images"], train_d["input_ids"], train_d["text_prefix_lens"], train_d["task_ids"]
    )
    val_ds = TensorDataset(
        val_d["images"], val_d["input_ids"], val_d["text_prefix_lens"], val_d["task_ids"]
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    tok = MiniTokenizer()
    cfg = MiniPaliGemmaConfig(vocab_size=tok.vocab_size, pad_id=tok.pad_id)
    model = MiniPaliGemma(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Mini-PaliGemma 参数量: {n_params / 1e6:.3f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for imgs, ids, p_lens, _ in train_loader:
            imgs = imgs.to(device)
            ids = ids.to(device)
            p_lens = p_lens.to(device)

            optimizer.zero_grad()
            logits = model(imgs, ids, p_lens)
            loss = compute_vlm_loss(logits, ids, cfg.num_vis_tokens, p_lens, pad_id=tok.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item())

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_loss, accs = evaluate(model, val_loader, device, tok.pad_id)
            acc_str = " | ".join(f"{k}:{v*100:.1f}%" for k, v in accs.items())
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train_loss={running/len(train_loader):.4f} | "
                f"val_loss={val_loss:.4f} | {acc_str} | {time.time()-t0:.1f}s"
            )

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "mini_paligemma.pt"
    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_path)
    print(f"[OK] 权重已保存至: {ckpt_path.resolve()}")


if __name__ == "__main__":
    main()
