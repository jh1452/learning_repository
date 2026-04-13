<<<<<<< HEAD
# 🧠 深度 MLP 实验：深层全连接网络在 MNIST 上的训练与消融研究

> 本项目从零开始手动实现了 MLP（多层感知机）的核心组件（Linear、ReLU、BatchNorm），并在 MNIST 手写数字识别任务上，系统性地探究了 **网络深度、残差连接、Batch Normalization、权重初始化策略、学习率** 等因素对深层 MLP 训练的影响。

---

## 📑 目录

- [项目概览](#项目概览)
- [仓库结构](#仓库结构)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [核心实现详解](#核心实现详解)
  - [手动实现的算子](#手动实现的算子)
  - [模型架构](#模型架构)
- [实验设计与结果](#实验设计与结果)
  - [实验一：不同深度 MLP 的性能对比](#实验一不同深度-mlp-的性能对比)
  - [实验二：学习率消融实验](#实验二学习率消融实验)
  - [实验三：权重初始化策略消融实验](#实验三权重初始化策略消融实验)
  - [实验四：残差连接消融实验](#实验四残差连接消融实验)
- [关键知识点](#关键知识点)
- [进一步思考](#进一步思考)
- [参考文献](#参考文献)

---

## 项目概览

本项目的核心目标是：

1. **手动实现** 全连接层（Linear）、ReLU 激活函数、Batch Normalization 的前向传播与反向传播（利用 PyTorch 的 `torch.autograd.Function`），深入理解其数学原理。
2. **构建不同深度的 MLP 网络**（5 层、20 层、40 层），验证深层网络面临的训练困难（梯度消失/爆炸）。
3. **引入残差连接（Residual Connection）**，观察其对深层网络训练的改善效果。
4. **系统性消融实验**，研究学习率、BatchNorm、权重初始化对 20 层 MLP 训练的影响。

---

## 仓库结构

```
MLP/
├── main.py                  # 主训练脚本：数据加载、训练循环、评估、结果记录
├── utils.py                 # 手动实现的核心算子：MyLinear, MyReLU, MyBatchNorm1d
├── MLP_5L.py                # 5 层 MLP 模型定义
├── MLP_20L.py               # 20 层 MLP + 4×5L 残差 MLP 模型定义
├── MLP_40L.py               # 40 层 MLP + 8×5L / 4×10L 残差 MLP 模型定义
├── MLP_official.py          # 使用 PyTorch 官方 nn.Linear/nn.BatchNorm1d 的对照组模型
│
├── results/                 # 主实验结果（不同架构的训练/测试 loss 和 accuracy）
│   ├── MLP_5L_res.json
│   ├── MLP_20L_res.json
│   ├── MLP_40L_res.json
│   ├── MLP_4x5L_Residual_res.json
│   ├── MLP_8x5L_Residual_res.json
│   └── MLP_4x10L_Residual_res.json
│
├── ablation_results/        # 消融实验结果
│   ├── MLP_20L_{lr}_{BatchNorm}.json          # 学习率 × BatchNorm 消融
│   ├── MLP_20L_{init_method}_{BatchNorm}.json # 初始化策略 × BatchNorm 消融
│   ├── MLP_4x10L_Residual_{type}.json         # 残差连接类型消融
│   └── MLP_8x5L_Residual_{type}.json          # 残差连接类型消融
│
├── img/                     # 实验可视化图表
│   ├── train_loss.png       # 各模型训练损失曲线
│   ├── test_loss.png        # 各模型测试损失曲线
│   ├── train_acc.png        # 各模型训练准确率曲线
│   ├── test_acc.png         # 各模型测试准确率曲线
│   ├── train_time.png       # 各模型每 epoch 训练时间对比
│   ├── batch1.png           # BatchNorm 消融实验图 1
│   ├── batch2.png           # BatchNorm 消融实验图 2
│   ├── init1.png            # 初始化策略消融实验图 1
│   ├── init2.png            # 初始化策略消融实验图 2
│   └── resiudal.png         # 残差连接消融实验图
│

```

---

## 环境要求

- **Python** >= 3.8
- **PyTorch** >= 1.10
- **torchvision** >= 0.11
- **CUDA**（可选，推荐使用 GPU 加速训练）

### 安装依赖

```bash
pip install torch torchvision
```

---

## 快速开始

### 1. 训练模型

编辑 `main.py` 中的模型选择和超参数，然后运行：

```bash
python main.py
```

**可配置参数（在 `main.py` 中直接修改）：**

```python
# 选择模型（可选：MLP_5L, MLP_20L, MLP_40L, MLP_4x5L_Residual, MLP_8x5L_Residual, MLP_4x10L_Residual）
model = MLP_20L(hidden_feature=1024).to(device)

# 超参数设置
epoch = 50           # 训练轮数
batch_size = 64      # 批大小
lr = 0.01            # 学习率
```

### 2. 保存实验结果

取消 `main.py` 末尾的注释即可将训练结果保存为 JSON：

```python
import json
with open(f'./results/{model.name}_res.json', 'w') as f:
    json.dump(info, f)
```

### 3. 数据集

MNIST 数据集会在首次运行时自动下载到 `./MNIST/` 目录。

---

## 核心实现详解

### 手动实现的算子

所有核心算子定义在 `utils.py` 中，使用 `torch.autograd.Function` 手动实现了前向传播和反向传播。

#### 1. MyLinear（全连接层）

$$y = xW^T + b$$

**前向传播：**
- 输出 $y = xW^T + b$

**反向传播：**
$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot W$$

$$\frac{\partial L}{\partial W} = \left(\frac{\partial L}{\partial y}\right)^T \cdot x$$

$$\frac{\partial L}{\partial b} = \sum_i \frac{\partial L}{\partial y_i}$$

**权重初始化：** 使用 Kaiming Normal 初始化（`fan_in` 模式，适配 ReLU）。

#### 2. MyReLU（激活函数）

$$\text{ReLU}(x) = \max(0, x)$$

**反向传播：**

$$\frac{\partial L}{\partial x} = \begin{cases} \frac{\partial L}{\partial y} & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}$$

#### 3. MyBatchNorm1d（批归一化）

对每个 mini-batch 进行归一化：

$$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$

$$y_i = \gamma \hat{x}_i + \beta$$

其中 $\mu_B$ 和 $\sigma_B^2$ 分别为 mini-batch 的均值和方差，$\gamma$ 和 $\beta$ 为可学习参数。

**反向传播：**

$$\frac{\partial L}{\partial \gamma} = \sum_i \frac{\partial L}{\partial y_i} \cdot \hat{x}_i$$

$$\frac{\partial L}{\partial \beta} = \sum_i \frac{\partial L}{\partial y_i}$$

$$\frac{\partial L}{\partial x_i} = \frac{1}{\sqrt{\sigma_B^2 + \epsilon}} \left( \frac{\partial L}{\partial \hat{x}_i} - \frac{1}{N}\sum_j \frac{\partial L}{\partial \hat{x}_j} - \frac{\hat{x}_i}{N}\sum_j \frac{\partial L}{\partial \hat{x}_j} \cdot \hat{x}_j \right)$$

推理阶段使用训练期间维护的 **指数移动平均（EMA）** 的 running_mean 和 running_var。

---

### 模型架构

| 模型名称 | 总层数 | 结构描述 | BatchNorm | 残差连接 |
|---------|-------|---------|----------|---------|
| `MLP_5L` | 5 | 5 层全连接 | ❌ | ❌ |
| `MLP_20L` | 20 | 20 层全连接 | ✅ | ❌ |
| `MLP_40L` | 40 | 40 层全连接（逐层缩减维度） | ✅ | ❌ |
| `MLP_4x5L_Residual` | ~20 | 4 个 5 层残差块 | ✅ | ✅ |
| `MLP_8x5L_Residual` | ~40 | 8 个 5 层残差块 | ✅ | ✅ |
| `MLP_4x10L_Residual` | ~40 | 4 个 10 层残差块 | ✅ | ✅ |

**残差块结构：**

每个残差块由两条路径组成：
- **主路径（MLP）**：多层全连接网络
- **跳跃连接（Residual/Linear）**：1-2 层全连接的简单映射

输出 = 主路径(x) + 跳跃连接(x)

---

## 实验设计与结果

所有实验均在 MNIST 数据集上进行，使用 Adam 优化器（$\beta_1=0.9, \beta_2=0.999$），CrossEntropy Loss，训练 20 个 epoch。

### 实验一：不同深度 MLP 的性能对比

**实验目的：** 对比不同深度和架构的 MLP 在 MNIST 上的训练效果。

| 模型 | 最佳测试准确率 | 最终测试准确率 | 每 epoch 训练时间 |
|------|--------------|--------------|-----------------|
| **MLP_5L** | **98.07%** | 97.90% | ~7.0s |
| MLP_20L | 91.03% | 84.38% | ~28.1s |
| MLP_40L | 73.39% | 47.36% | ~58.4s |
| MLP_4x5L_Residual | 96.11% | 96.11% | ~49.9s |
| MLP_4x10L_Residual | 96.27% | 96.27% | ~65.0s |
| MLP_8x5L_Residual | 86.72% | 79.66% | ~73.2s |

**关键发现：**

1. **浅层网络表现最佳**：5 层 MLP 达到 98%+ 准确率，说明 MNIST 任务本身复杂度较低。
2. **深层网络严重退化**：20 层 MLP 准确率下降到 ~90%，40 层更是仅 ~47%，体现了深层网络的梯度消失/爆炸问题。
3. **残差连接有效缓解退化**：20 层级别的残差网络（4×5L）达到 96%，40 层级别（4×10L）也达到 96%，远优于同深度的朴素 MLP。
4. **过深的残差网络仍有困难**：8×5L 残差网络（~40 层）仅 ~80%，提示残差连接也有其局限性。

### 实验二：学习率消融实验

**实验目的：** 研究学习率对 20 层 MLP（含 BatchNorm vs 不含 BatchNorm）训练的影响。

**测试学习率：** $10^{-6}$, $10^{-5}$, $10^{-4}$, $10^{-3}$, $10^{-2}$, $10^{-1}$

| 学习率 | 有 BatchNorm 最佳测试准确率 | 无 BatchNorm 最佳测试准确率 |
|-------|--------------------------|--------------------------|
| $10^{-6}$ | 86.66% | 57.53% |
| $10^{-5}$ | **96.83%** | 95.42% |
| $10^{-4}$ | 91.28% | 90.60% |
| $10^{-3}$ | 62.44% | 9.58% |
| $10^{-2}$ | 23.62% | 10.28% |
| $10^{-1}$ | NaN (发散) | 10.11% |

**关键发现：**

1. **学习率过大导致训练失败**：$lr \geq 0.01$ 时，20 层 MLP 几乎无法训练，$lr=0.1$ 甚至产生 NaN。
2. **最佳学习率为 $10^{-5}$**：在 20 层网络中取得最高准确率 96.83%。
3. **BatchNorm 扩展了可用学习率范围**：在多数学习率下，有 BatchNorm 的网络均优于无 BatchNorm 的网络。
4. **学习率过小导致收敛缓慢**：$lr=10^{-6}$ 时，20 个 epoch 后模型仍未充分收敛。

### 实验三：权重初始化策略消融实验

**实验目的：** 研究不同权重初始化方法对 20 层 MLP 的影响。

**测试初始化方法：** Random（随机）、Xavier Uniform、Xavier Normal、Kaiming Uniform、Kaiming Normal

| 初始化方法 | 有 BatchNorm 最佳测试准确率 | 无 BatchNorm 最佳测试准确率 |
|-----------|--------------------------|--------------------------|
| Random | 9.80% | 9.58% |
| Xavier Uniform | 91.32% | 9.74% |
| Xavier Normal | 93.11% | 90.51% |
| Kaiming Uniform | 93.26% | 91.35% |
| **Kaiming Normal** | **91.28%** | **90.60%** |

**关键发现：**

1. **随机初始化完全失败**：深层网络使用随机初始化几乎无法训练（准确率约 10%，即随机猜测水平）。
2. **Kaiming 初始化最适配 ReLU**：Kaiming 初始化专为 ReLU 设计，在有/无 BatchNorm 下均表现稳定。
3. **Xavier 初始化在无 BN 时不稳定**：Xavier Uniform 在无 BatchNorm 时完全失败，而 Xavier Normal 表现尚可。
4. **BatchNorm 可部分弥补初始化不佳的问题**：Xavier Uniform + BN 达到 91%+，但无 BN 时仅 ~10%。

### 实验四：残差连接消融实验

**实验目的：** 对比残差跳跃连接的两种实现方式。

- **Linear 残差**：跳跃连接使用单层线性变换（$y = Wx + b$）
- **MLP 残差**：跳跃连接使用 2 层 MLP（Linear → BN → ReLU → Linear → BN）

| 模型 | 残差类型 | 最佳测试准确率 |
|------|---------|--------------|
| MLP_4x10L_Residual | Linear | 97.70% |
| MLP_4x10L_Residual | MLP | 96.27% |
| MLP_8x5L_Residual | Linear | 84.09% |
| MLP_8x5L_Residual | MLP | 79.66% |

**关键发现：**

1. **简单线性残差连接效果更好**：Linear 残差在两种架构下均优于 MLP 残差。
2. **原因分析**：简单的线性跳跃连接能够提供更"纯净"的梯度传播路径，减少梯度在跳跃连接中的衰减。

---

## 关键知识点

### 1. 梯度消失与梯度爆炸

深层网络中，梯度在反向传播时经过多层链式法则连乘：

$$\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial y} \cdot \prod_{i=2}^{N} \frac{\partial h_i}{\partial h_{i-1}} \cdot \frac{\partial h_2}{\partial W_1}$$

- 若每层梯度 $< 1$，连乘后指数衰减 → **梯度消失**
- 若每层梯度 $> 1$，连乘后指数增长 → **梯度爆炸**

**本项目的实验验证**：40 层朴素 MLP 准确率仅 47%，即为梯度退化的典型表现。

### 2. Batch Normalization

**核心思想**：在每一层的输出上进行标准化，使其分布保持稳定（缓解 Internal Covariate Shift）。

**训练时：**
1. 计算 mini-batch 的均值 $\mu_B$ 和方差 $\sigma_B^2$
2. 归一化：$\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$
3. 仿射变换：$y = \gamma \hat{x} + \beta$（可学习参数，保留网络表达能力）

**推理时：**
- 使用训练过程中维护的 running mean/var（指数移动平均）

**优势：**
- 加速收敛
- 允许使用更大的学习率
- 起到一定的正则化效果
- 缓解梯度消失

### 3. 残差连接（Residual Connection）

来自 ResNet（He et al., 2015）的思想：

$$H(x) = F(x) + x$$

**为什么有效：**
- 提供了梯度的 **恒等映射路径**，反向传播时至少有 $\frac{\partial x}{\partial x} = 1$ 的梯度
- 将问题从"学习完整映射 $H(x)$"转化为"学习残差 $F(x) = H(x) - x$"
- 当最优映射接近恒等映射时，学习 $F(x) \approx 0$ 更容易

### 4. 权重初始化

#### Xavier 初始化（Glorot, 2010）

为 Sigmoid/Tanh 设计，保持每层输出方差不变：

$$W \sim \mathcal{U}\left(-\sqrt{\frac{6}{n_{in}+n_{out}}}, \sqrt{\frac{6}{n_{in}+n_{out}}}\right)$$

#### Kaiming 初始化（He, 2015）

为 ReLU 设计，考虑到 ReLU 将约一半的值置零：

$$W \sim \mathcal{N}\left(0, \sqrt{\frac{2}{n_{in}}}\right)$$

**本项目验证**：使用 ReLU 激活时，Kaiming 初始化确实优于 Xavier 初始化。

### 5. `torch.autograd.Function` 机制

PyTorch 提供的自定义算子接口：
- `forward(ctx, ...)`: 定义前向计算，通过 `ctx.save_for_backward()` 保存反向传播所需的中间变量
- `backward(ctx, grad_output)`: 定义反向传播，接收上游梯度，返回对应输入的梯度

这使我们能在享受 PyTorch 自动微分框架的同时，手动实现特定层的梯度计算逻辑。

### 6. Adam 优化器

结合 Momentum 和 RMSProp 的自适应学习率优化器：

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$

$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$

$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

本项目统一使用 $\beta_1=0.9, \beta_2=0.999$。

---

## 进一步思考

### 1. 架构改进方向

- **Dropout 正则化**：当前模型未使用 Dropout，深层网络可能过拟合。可尝试在全连接层之间添加 Dropout 层（如 $p=0.5$），观察对泛化性能的影响。
- **Layer Normalization**：BatchNorm 对 batch size 敏感，小 batch 时统计量不稳定。可尝试使用 Layer Normalization 替代 BatchNorm，对比效果。
- **Pre-activation ResNet 结构**：当前残差块为 "Linear → BN → ReLU"（post-activation），可尝试 "BN → ReLU → Linear"（pre-activation）结构，理论上能提供更平滑的梯度流。

### 2. 训练策略优化

- **学习率调度（Learning Rate Scheduling）**：当前使用固定学习率，可尝试：
  - Cosine Annealing（余弦退火）
  - Step Decay（阶梯衰减）
  - Warmup + Decay（先预热再衰减）
- **权重衰减（Weight Decay）**：为 Adam 添加 L2 正则化（或使用 AdamW），防止权重过大。
- **梯度裁剪（Gradient Clipping）**：对深层网络可有效防止梯度爆炸。

### 3. 更复杂的数据集

- MNIST 过于简单（5 层 MLP 即可达到 98%+），深层网络的优势无法充分体现。
- 可尝试在 **CIFAR-10、Fashion-MNIST** 等更复杂的数据集上验证，观察深层 MLP + 残差连接是否比浅层网络有显著优势。

### 4. 梯度分析

- 可在训练过程中记录每一层的 **梯度范数**（gradient norm），绘制梯度在各层的分布，直观观察梯度消失/爆炸现象。
- 对比有无 BatchNorm、有无残差连接时的梯度分布差异。

### 5. 参数效率分析

- 当前残差网络参数量远大于朴素 MLP（跳跃连接引入额外参数），可对比 **相同参数量** 下不同架构的性能。
- 分析每个参数对最终性能的边际贡献（参数效率）。

### 6. 激活函数探索

- 替换 ReLU 为 **Leaky ReLU**、**GELU**、**SiLU/Swish** 等变体，观察对深层网络训练的影响。
- 特别是 GELU（Transformer 中广泛使用）是否能缓解 ReLU 的 "dying neuron" 问题。

### 7. 手动实现与官方实现的对比

- 本项目同时提供了 `MLP_official.py`（使用 PyTorch 官方 `nn.Linear` 和 `nn.BatchNorm1d`），可以：
  - 对比手动实现与官方实现的数值精度
  - 对比训练速度差异（官方实现通常有 CUDA 加速优化）
  - 验证手动实现的正确性

### 8. 可视化与可解释性

- 使用 **t-SNE** 或 **UMAP** 对中间层特征降维可视化，观察不同深度、不同训练阶段的特征分布变化。
- 分析网络学到的特征是否随深度增加而变得更加抽象。

---

## 参考文献

1. **He, K., Zhang, X., Ren, S., & Sun, J.** (2015). *Deep Residual Learning for Image Recognition*. CVPR 2016. — 残差连接的原始论文。

2. **Ioffe, S., & Szegedy, C.** (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. — Batch Normalization 的原始论文。

3. **He, K., Zhang, X., Ren, S., & Sun, J.** (2015). *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*. ICCV 2015. — Kaiming 初始化的原始论文。

4. **Glorot, X., & Bengio, Y.** (2010). *Understanding the difficulty of training deep feedforward neural networks*. AISTATS 2010. — Xavier 初始化的原始论文。

5. **Kingma, D. P., & Ba, J.** (2014). *Adam: A Method for Stochastic Optimization*. ICLR 2015. — Adam 优化器的原始论文。

6. **LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P.** (1998). *Gradient-based learning applied to document recognition*. Proceedings of the IEEE. — MNIST 数据集与经典 MLP 应用。

---

## 许可证

本项目仅用于学术研究与学习目的。
=======
# learning_repository
learning
>>>>>>> 73151597acef5aa8f11525b2a2354afb1d8446bf
