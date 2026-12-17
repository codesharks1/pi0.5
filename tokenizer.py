"""极简透明 Tokenizer（搬砖层：已完整实现）。

特点：
- 零外部依赖，词表固定且人类肉眼可读（< 80 tokens）
- 明确区分 Prefix 与 Suffix：
  输入序列 = [Text Prefix tokens..., <sep>, Text Suffix tokens..., <eos>, <pad>...]
  （视觉 tokens 会在模型前向时拼在 Text Prefix 的最前面！）
- <sep> 严格对应 PaliGemma 论文里的 `\n` 分隔符：
  Prefix 包含：[Visual Tokens (64个)] + [Text Prefix] + [<sep>]
  Suffix 包含：[Text Suffix] + [<eos>]
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from env import ACTIONS, GRID_SIZE, loc_token


class MiniTokenizer:
    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    SEP_TOKEN = "<sep>"

    def __init__(self) -> None:
        base_words = [
            self.PAD_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN,
            self.SEP_TOKEN,
            # 任务前缀
            "qa",
            "detect",
            "hl",
            "ll",
            "subtask",
            "state",
            # 问答与指令词
            "what",
            "color",
            "is",
            "the",
            "where",
            "gripper",
            "holding",
            "clean",
            "table",
            "pick",
            "place",
            "in",
            "done",
            # 物体与属性
            "apple",
            "bowl",
            "distractor",
            "red",
            "blue",
            "green",
            "yellow",
            "yes",
            "no",
            "left",
            "right",
            "top",
            "bottom",
            "open",
            "closed",
        ]
        loc_words = [loc_token(i) for i in range(GRID_SIZE)]
        vocab = base_words + loc_words + list(ACTIONS)

        self.itos: List[str] = vocab
        self.stoi: Dict[str, int] = {tok: i for i, tok in enumerate(vocab)}

        self.pad_id = self.stoi[self.PAD_TOKEN]
        self.bos_id = self.stoi[self.BOS_TOKEN]
        self.eos_id = self.stoi[self.EOS_TOKEN]
        self.sep_id = self.stoi[self.SEP_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> List[int]:
        tokens = text.strip().split()
        ids = []
        for t in tokens:
            if t not in self.stoi:
                raise KeyError(f"Unknown token '{t}' in text: {text!r}")
            ids.append(self.stoi[t])
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        specials = {self.pad_id, self.bos_id, self.eos_id, self.sep_id}
        out = []
        for i in ids:
            if skip_special and i in specials:
                continue
            if 0 <= i < len(self.itos):
                out.append(self.itos[i])
        return " ".join(out)

    def encode_pair(
        self, prefix_text: str, suffix_text: str, max_text_len: int = 24
    ) -> Tuple[List[int], int]:
        """编码 (prefix, suffix) 为定长序列。

        返回:
            input_ids: 长度为 max_text_len 的 token id 列表
                       格式: [prefix_ids..., <sep>, suffix_ids..., <eos>, <pad>...]
            text_prefix_len: 文本侧 Prefix 的长度（包含末尾的 <sep>！）
                             注意：模型拼接视觉 token 后，总 Prefix 长度 = N_vis + text_prefix_len
        """
        prefix_ids = self.encode(prefix_text) + [self.sep_id]
        suffix_ids = self.encode(suffix_text) + [self.eos_id]
        text_prefix_len = len(prefix_ids)

        seq = prefix_ids + suffix_ids
        if len(seq) > max_text_len:
            raise ValueError(
                f"Sequence length {len(seq)} exceeds max_text_len={max_text_len}: "
                f"{prefix_text!r} | {suffix_text!r}"
            )
        seq = seq + [self.pad_id] * (max_text_len - len(seq))
        return seq, text_prefix_len

    def encode_prefix_for_infer(self, prefix_text: str) -> List[int]:
        """推理时只编码 Prefix + <sep>，之后自回归生成 Suffix。"""
        return self.encode(prefix_text) + [self.sep_id]
