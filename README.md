# Mini-PaliGemma + π0.5 左半边（纯 PyTorch 极简实战）

本项目是「30 天 VLA 路线 A」阶段 1 + B 站《从零开始学 VLA》Lesson 2（方案 A）的核心实战仓库：
用约 220 行纯 PyTorch 从零搭建 **1:1 机制缩微版 PaliGemma + π0.5 左半边**，在 64×64 合成桌面环境中用**单一 Cross-Entropy Loss** 联合训练 4 类任务（WD 问答 + BBox `<loc>` 检测 + HL 拆子任务 + LL 离散动作），1~2 分钟内实现从 `"clean table"` 到抓苹果放进碗里的闭环控制。

## 为什么参考开源但仍选择手写 200 行？
在动手前已调研 GitHub 主流参考实现：
- **`google-research/big_vision`**（Apache-2.0，PaliGemma 官方 JAX 参考）：最权威的 Prefix 双向 / Suffix 因果 Mask 与 `<loc>` 坐标规范来源，但基于 JAX 且工程体量庞大。
- **`hkproj/pytorch-paligemma`**（MIT，PyTorch 逐行复现）：适合对照阅读完整 3B 权重加载与 KV-Cache，但默认耦合 3B 推理权重，无法在 1~2 分钟内从零训通闭环 VLA。
- **`Physical-Intelligence/openpi`**（Apache-2.0，π0 / π0.5 官方）：定义了高层子任务 + 底层 State/Action 统一表达，将在**阶段 2（LIBERO 实验）**直接复用。

本仓库严格对齐上述三者的核心张量流与 Mask 语义，同时剥离所有黑盒库，专为**手撕原理 + 1 分钟可控消融 + 科普演示**而设计。

## 你的 3 道核心手写任务（练肌肉区）

打开 [`model.py`](./model.py)，只需补全以下 3 处 `TODO`（其余环境、数据生成、训练、闭环可视化和单元测试已全部就绪）：

1. **`TODO 1A & 1B`（Patchify & 多模态拼接）**：`MiniSigLIP.patchify_and_embed` 与 `MiniPaliGemma.build_multimodal_inputs`
   - 核心坑点：切完 patch `(B, D, 8, 8)` 后如何正确变成 `(B, 64, D)` 而不把通道维和空间维搅乱；视觉 token 在前、文本 token 在后的拼接顺序。
2. **`TODO 2`（PaliGemma 核心 2D Attention Mask）**：`build_paligemma_attention_mask`
   - 核心坑点：Prefix 内部全双向（让图像能“看到”你的指令）、Prefix 严禁偷看 Suffix、Suffix 严格因果、所有有效位置屏蔽 `<pad>`。
3. **`TODO 3`（单一 Cross-Entropy + `-100` Loss Mask）**：`compute_vlm_loss`
   - 核心坑点：Next-Token Prediction 的 shift-by-1 下标对齐，特别是 **Prefix 最后一个 token `<sep>` 必须负责预测 Suffix 第 1 个 token**（90% 新手会错位多 mask 一位！）。

## 快速运行命令（复用本机已有 CUDA 环境，不写 C 盘）

本机 `D:\Anaconda\envs\mujoco_env\python.exe` 已内置 PyTorch 2.10 + CUDA，可直接执行：

```powershell
cd D:\gemini\projects\mini-paligemma-vla
$PY = "D:\Anaconda\envs\mujoco_env\python.exe"

# 1. 生成 4 合一合成数据集（约 2 秒）
& $PY generate_data.py

# 2. 运行 8 项严苛自测（每写完 1 个 TODO 跑一次）
& $PY test_homework.py

# 3. 全部 8/8 PASS 后，启动训练（RTX 4070 上约 1~2 分钟）
& $PY train.py --epochs 25

# 4. 闭环抓取评测 & 导出动画 outputs/rollout.gif
& $PY rollout.py --episodes 20
```

## 验收标准
- [ ] `test_homework.py` 8/8 全部 `[PASS]`
- [ ] `train.py` 跑通，4 类任务（WD / BBox / HL / LL）验证集准确率均稳定收敛
- [ ] `rollout.py` 闭环抓取成功率达标并成功生成 `outputs/rollout.gif`
- [ ] 合上代码，能 3 分钟口述清楚每个 Tensor 的维度流向与 2D Mask / Loss Mask 边界
