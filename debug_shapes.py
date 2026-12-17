"""调试探针脚本（搬砖层：只负责打印真实数据与各环节输入/输出形状，不含任何 TODO 答案）。

运行方式：
    & D:\Anaconda\envs\mujoco_env\python.exe D:\gemini\projects\mini-paligemma-vla\debug_shapes.py
"""

from __future__ import annotations

from pathlib import Path
import torch

from model import (
    MiniPaliGemma,
    MiniPaliGemmaConfig,
    build_paligemma_attention_mask,
    compute_vlm_loss,
)
from tokenizer import MiniTokenizer


def inspect_real_batch() -> None:
    print("=" * 68)
    print("1) 真实训练数据 2 条样本长什么样？（进入模型前）")
    print("=" * 68)
    tok = MiniTokenizer()
    data_path = Path(__file__).parent / "data" / "train_tensors.pt"
    d = torch.load(data_path, weights_only=True)

    # 故意挑 2 条不同任务（比如第 0 条 LL 和第 1 条 HL）方便观察不同 prefix_len
    imgs = d["images"][:2]
    ids = d["input_ids"][:2]
    text_p_lens = d["text_prefix_lens"][:2]
    N_vis = 64
    B, L_txt = ids.shape
    T = N_vis + L_txt

    print(f"images           : shape={tuple(imgs.shape)}, dtype={imgs.dtype}")
    print(f"input_ids        : shape={tuple(ids.shape)}, dtype={ids.dtype}")
    print(f"text_prefix_lens : shape={tuple(text_p_lens.shape)}, values={text_p_lens.tolist()}")
    print(f"total_prefix_lens: values={(text_p_lens + N_vis).tolist()}  (= N_vis:{N_vis} + text_prefix_lens)")
    print(f"total_len (T)    : {T}  (= N_vis:{N_vis} + L_txt:{L_txt})\n")

    for b in range(B):
        p = int(text_p_lens[b].item())
        toks = [tok.itos[i] for i in ids[b].tolist()]
        prefix_str = " ".join(toks[:p])
        suffix_str = " ".join(t for t in toks[p:] if t != "<pad>")
        n_pad = sum(1 for t in toks if t == "<pad>")
        print(f"  样本 {b}:")
        print(f"    Prefix (长 {p:2d}): {prefix_str}")
        print(f"    Suffix (有效)  : {suffix_str}")
        print(f"    Pad 数量       : {n_pad} (pad_id={tok.pad_id})")

    # 看看 pad_mask 长什么样
    vis_pad = torch.zeros((B, N_vis), dtype=torch.bool)
    txt_pad = ids == tok.pad_id
    pad_mask = torch.cat([vis_pad, txt_pad], dim=1)
    print(f"\npad_mask         : shape={tuple(pad_mask.shape)}, dtype={pad_mask.dtype}")
    print(f"  样本 0 的文本区 pad_mask (后 {L_txt} 位): {pad_mask[0, N_vis:].int().tolist()}")
    print(f"  样本 1 的文本区 pad_mask (后 {L_txt} 位): {pad_mask[1, N_vis:].int().tolist()}")


def inspect_todo1() -> None:
    print("\n" + "=" * 68)
    print("2) 探针 TODO 1A / 1B（你的多模态输入输出）")
    print("=" * 68)
    cfg = MiniPaliGemmaConfig(d_model=32, n_heads=4, vision_layers=1, llm_layers=2, vocab_size=50)
    model = MiniPaliGemma(cfg)
    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.tensor([[4, 5, 3, 8, 2, 0], [4, 3, 9, 10, 2, 0]], dtype=torch.long)
    try:
        vis = model.vision_encoder.patchify_and_embed(imgs)
        print(f"TODO 1A patchify_and_embed 输出: shape={tuple(vis.shape)}, dtype={vis.dtype}")
    except NotImplementedError as e:
        print(f"TODO 1A 尚未实现: {e}")

    try:
        mm = model.build_multimodal_inputs(imgs, ids)
        print(f"TODO 1B build_multimodal_inputs 输出: shape={tuple(mm.shape)}, dtype={mm.dtype}")
    except NotImplementedError as e:
        print(f"TODO 1B 尚未实现: {e}")


def inspect_todo2() -> None:
    print("\n" + "=" * 68)
    print("3) 探针 TODO 2（用迷你 T=6 样本打印你构造的 2D Attention Mask）")
    print("=" * 68)
    prefix_lens = torch.tensor([3, 4], dtype=torch.long)
    pad_mask = torch.tensor(
        [
            [False, False, False, False, False, True],   # 样本0: 位置5是 <pad>
            [False, False, False, False, False, False],  # 样本1: 无 <pad>
        ],
        dtype=torch.bool,
    )
    print(f"输入 prefix_lens : shape={tuple(prefix_lens.shape)}, values={prefix_lens.tolist()}")
    print(f"输入 total_len   : 6")
    print(f"输入 pad_mask    : shape={tuple(pad_mask.shape)}, int=\n{pad_mask.int()}")

    try:
        mask = build_paligemma_attention_mask(prefix_lens, total_len=6, pad_mask=pad_mask)
        print(f"\n你的输出 mask    : shape={tuple(mask.shape)}, dtype={mask.dtype}, device={mask.device}")
        if mask.dim() == 4:
            print("样本 0 (prefix_len=3, pos5=pad) 的 6x6 矩阵 (1=可见, 0=屏蔽):")
            print(mask[0, 0].int())
            print("样本 1 (prefix_len=4, 无pad)    的 6x6 矩阵 (1=可见, 0=屏蔽):")
            print(mask[1, 0].int())
        else:
            print("当前维度不是 4 维 (B, 1, T, T)，打印原始张量：\n", mask)
    except NotImplementedError as e:
        print(f"\n[等待实现] {e}")


def inspect_todo3() -> None:
    print("\n" + "=" * 68)
    print("4) 探针 TODO 3（迷你 Loss 输入与你的输出）")
    print("=" * 68)
    B, N_vis, L_txt, V = 2, 4, 6, 12
    input_ids = torch.tensor(
        [
            [5, 6, 3, 8, 2, 0],   # P=3 (<sep>在下标2), Suffix=[8, 2], pad=0
            [5, 3, 9, 10, 2, 0],  # P=2 (<sep>在下标1), Suffix=[9, 10, 2], pad=0
        ],
        dtype=torch.long,
    )
    text_prefix_lens = torch.tensor([3, 2], dtype=torch.long)
    logits = torch.randn(B, N_vis + L_txt, V)
    print(f"输入 logits           : shape={tuple(logits.shape)}  (B={B}, N_vis+L_txt={N_vis+L_txt}, V={V})")
    print(f"输入 input_ids        : shape={tuple(input_ids.shape)}\n{input_ids}")
    print(f"输入 text_prefix_lens : {text_prefix_lens.tolist()}, num_vis_tokens={N_vis}, pad_id=0")

    try:
        loss = compute_vlm_loss(logits, input_ids, N_vis, text_prefix_lens, pad_id=0)
        print(f"\n你的输出 loss         : shape={tuple(loss.shape)}, value={loss.item():.6f}")
    except NotImplementedError as e:
        print(f"\n[等待实现] {e}")


if __name__ == "__main__":
    inspect_real_batch()
    inspect_todo1()
    inspect_todo2()
    inspect_todo3()
