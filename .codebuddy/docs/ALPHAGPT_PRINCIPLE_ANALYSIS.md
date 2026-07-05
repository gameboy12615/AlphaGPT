# AlphaGPT 技术原理深度解析

> AlphaGPT 是一套面向 **Solana Meme 生态** 的「因子挖掘 + 实盘执行」加密量化系统。
> 核心思想：**不直接预测价格，而是用 Transformer 自动生成可解释的因子公式，通过回测打分筛选，再用强化学习优化公式生成器，最后把高分公式接入链上实时执行与风控。**
> 社区曾用开源版本管理过 1.66 亿人民币规模资金。

---

## 目录

1. [整体技术框架](#1-整体技术框架)
2. [数据管线模块 (data_pipeline)](#2-数据管线模块-data_pipeline)
3. [模型核心模块 (model_core)](#3-模型核心模块-model_core)
4. [策略管理模块 (strategy_manager)](#4-策略管理模块-strategy_manager)
5. [交易执行模块 (execution)](#5-交易执行模块-execution)
6. [看板模块 (dashboard)](#6-看板模块-dashboard)
7. [关键算法原理详解](#7-关键算法原理详解)
8. [数据流转全景图](#8-数据流转全景图)

---

## 1. 整体技术框架

### 1.1 分层架构总览

AlphaGPT 采用 **清晰分层** 的工程设计，把"策略研究"和"交易执行"彻底解耦：

```mermaid
graph TB
    subgraph 数据层["📊 数据层 (data_pipeline)"]
        A1[Birdeye API] --> A2[DexScreener API]
        A2 --> A3[PostgreSQL / TimescaleDB]
    end

    subgraph 研究层["🧠 研究层 (model_core)"]
        B1[特征工程<br/>Factors] --> B2[算子语言<br/>OPS]
        B2 --> B3[StackVM<br/>公式执行器]
        B3 --> B4[回测引擎<br/>Backtest]
        B4 --> B5[AlphaGPT<br/>Transformer]
        B5 -->|生成| B3
        B5 -->|奖励| B4
        B5 --> B6["best_meme_strategy.json"]
    end

    subgraph 执行层["⚙️ 执行层 (strategy_manager + execution)"]
        C1[StrategyRunner] --> C2[风控引擎 RiskEngine]
        C2 --> C3[组合管理 Portfolio]
        C3 --> C4[SolanaTrader]
        C4 --> C5[Jupiter 聚合器]
        C4 --> C6[Solana RPC]
    end

    subgraph 展示层["🖥️ 展示层 (dashboard)"]
        D1[Streamlit 看板] --> D2[持仓/PnL]
        D1 --> D3[市场扫描]
        D1 --> D4[紧急止损]
    end

    数据层 -->|OHLCV + 流动性| 研究层
    研究层 -->|最优公式| 执行层
    数据层 -->|实时数据| 执行层
    执行层 -->|portfolio_state.json| 展示层
    数据层 -->|市场快照| 展示层
```

### 1.2 核心设计哲学

| 设计点 | 传统量化 | AlphaGPT 做法 |
|--------|----------|---------------|
| 策略来源 | 人工编写因子 | **Transformer 自动生成因子公式** |
| 策略形式 | 黑盒模型 | **Token 序列 = 可解释公式** |
| 优化方式 | 监督学习拟合价格 | **强化学习 (REINFORCE) + 回测奖励** |
| 预测目标 | 预测收益率 | **生成高回测得分的公式** |
| 执行耦合 | 策略与交易混合 | **策略层只输出信号分数，执行层独立** |

### 1.3 主流程（数据到实盘）

```mermaid
graph LR
    S1[1. 抓取链上行情] --> S2[2. 入库 TimescaleDB]
    S2 --> S3[3. 特征工程<br/>转成因子张量]
    S3 --> S4[4. Transformer<br/>生成公式 token]
    S4 --> S5[5. StackVM<br/>执行公式→因子信号]
    S5 --> S6[6. 回测评分]
    S6 -->|奖励反馈| S4
    S6 -->|训练完成| S7[7. 保存最优公式]
    S7 --> S8[8. 实盘扫描<br/>Top N 代币打分]
    S8 --> S9[9. 风控过滤]
    S9 --> S10[10. Jupiter 下单]
    S10 --> S11[11. 持仓管理<br/>止盈/止损/移动止盈]
```

---

## 2. 数据管线模块 (data_pipeline)

### 2.1 模块职责

负责从链上数据源拉取代币元数据与 OHLCV 行情，清洗后写入 PostgreSQL/TimescaleDB，为模型训练和实盘推理提供数据基础。

### 2.2 模块结构

```
data_pipeline/
├── config.py              # 配置（API Key、DB、过滤阈值）
├── db_manager.py          # 数据库连接与 Schema 管理
├── providers/             # 数据源抽象层
│   ├── base.py            #   DataProvider 抽象基类
│   ├── birdeye.py         #   Birdeye 数据源（主力）
│   └── dexscreener.py     #   DexScreener 数据源（备用）
├── fetcher.py             # 早期版本抓取器（已被 providers 取代）
├── processor.py           # 数据清洗 + 基础因子计算
├── data_manager.py        # 管线编排器（核心）
└── run_pipeline.py        # 入口脚本
```

### 2.3 数据管线流程

```mermaid
graph TB
    Start([run_pipeline.py]) --> DM[DataManager]
    DM --> Init[initialize<br/>连接DB + 建表]
    Init --> Sync[pipeline_sync_daily]

    subgraph Sync["每日同步流程"]
        direction TB
        T1[Step1: 获取 Trending Tokens<br/>Birdeye API] --> T2[Step2: 过滤<br/>流动性/FDV 阈值]
        T2 --> T3[Step3: upsert_tokens<br/>写入 tokens 表]
        T3 --> T4[Step4: 并发拉取 OHLCV<br/>Semaphore=20]
        T4 --> T5[Step5: 批量写入 ohlcv 表<br/>batch_size=20]
    end

    Sync --> End([完成])
```

### 2.4 关键算法

#### 2.4.1 代币筛选过滤

```python
# data_manager.py - 流动性与 FDV 双重过滤
if liq < Config.MIN_LIQUIDITY_USD: continue   # 流动性 < $50万 剔除
if fdv < Config.MIN_FDV: continue              # FDV < $1000万 剔除
if fdv > Config.MAX_FDV: continue              # FDV 过大剔除（专注早期高成长）
```

**设计意图**：剔除流动性差（无法进出）和市值过大（增长空间小）的代币，聚焦 Solana Meme 生态的**早期高成长代币**。

#### 2.4.2 数据库 Schema（TimescaleDB 超表）

```mermaid
erDiagram
    tokens ||--o{ ohlcv : "address"
    tokens {
        TEXT address PK
        TEXT symbol
        TEXT name
        INT decimals
        TEXT chain
        TIMESTAMP last_updated
    }
    ohlcv {
        TIMESTAMP time PK
        TEXT address PK
        DOUBLE open
        DOUBLE high
        DOUBLE low
        DOUBLE close
        DOUBLE volume
        DOUBLE liquidity
        DOUBLE fdv
        TEXT source
    }
```

`ohlcv` 表通过 `create_hypertable` 转为 TimescaleDB **超表**，按时间自动分区，大幅提升时序查询性能。

#### 2.4.3 并发控制与限流

- **Semaphore(20)**：限制并发请求数，避免触发 API 限流
- **429 重试机制**：遇到限流自动 `sleep(2)` 后重试
- **批量写入**：每 20 个代币一批，使用 `copy_records_to_table` 高速导入

#### 2.4.4 数据清洗 (processor.py)

```python
# 清洗逻辑
1. drop_duplicates(subset=['time', 'address'])  # 去重
2. sort_values('time')                           # 按时间排序
3. close.ffill()                                 # 价格前向填充
4. open/high/low.fillna(close)                   # 缺失用收盘价补
5. volume.fillna(0)                              # 成交量补0
6. filter(close > 1e-15)                         # 剔除归零代币
```

---

## 3. 模型核心模块 (model_core)

> **这是 AlphaGPT 的灵魂。** 它不是预测模型，而是一个"自动写因子的系统"。

### 3.1 模块结构

```
model_core/
├── config.py        # 模型配置（设备、批次、公式长度等）
├── vocab.py         # 公式词表（特征 + 算子 = Token 词典）
├── factors.py       # 特征工程（6基础 + 12高级因子）
├── ops.py           # 算子定义（12个算子，JIT加速）
├── vm.py            # StackVM 栈式虚拟机（执行公式）
├── backtest.py      # 回测引擎（含滑点、手续费、回撤惩罚）
├── data_loader.py   # 数据加载器（DB → 张量）
├── alphagpt.py      # AlphaGPT Transformer 模型 + 正则化
└── engine.py        # 训练引擎（REINFORCE 强化学习）
```

### 3.2 公式语言体系

AlphaGPT 把因子定义为 **Token 序列**，由「特征」和「算子」组成，类似一门**栈式虚拟机语言**。

#### 3.2.1 词表结构 (vocab.py)

```mermaid
graph LR
    subgraph Vocab["公式词表 FormulaVocab"]
        subgraph Features["特征 Tokens (0~5)"]
            F0["0: RET<br/>对数收益"]
            F1["1: LIQ_SCORE<br/>流动性健康度"]
            F2["2: PRESSURE<br/>买卖压力"]
            F3["3: FOMO<br/>成交量加速度"]
            F4["4: DEV<br/>价格偏离均值"]
            F5["5: LOG_VOL<br/>对数成交量"]
        end
        subgraph Operators["算子 Tokens (6~17)"]
            O0["6: ADD"]
            O1["7: SUB"]
            O2["8: MUL"]
            O3["9: DIV"]
            O4["10: NEG"]
            O5["11: ABS"]
            O6["12: SIGN"]
            O7["13: GATE"]
            O8["14: JUMP"]
            O9["15: DECAY"]
            O10["16: DELAY1"]
            O11["17: MAX3"]
        end
    end
```

**词表设计精妙之处**：
- 特征 Token ID = `[0, feature_count)`
- 算子 Token ID = `[feature_count, feature_count + op_count)`
- 通过 `token < feature_count` 即可判断是特征还是算子

#### 3.2.2 算子详解 (ops.py)

所有算子使用 `@torch.jit.script` 加速，作用于时序张量：

| 算子 | 元数 | 数学定义 | 用途 |
|------|------|----------|------|
| `ADD` | 2 | `x + y` | 因子组合 |
| `SUB` | 2 | `x - y` | 因子差异 |
| `MUL` | 2 | `x * y` | 因子交互 |
| `DIV` | 2 | `x / (y + 1e-6)` | 比率因子 |
| `NEG` | 1 | `-x` | 反向信号 |
| `ABS` | 1 | `\|x\|` | 绝对强度 |
| `SIGN` | 1 | `sign(x)` | 方向信号 |
| `GATE` | 3 | `cond>0 ? x : y` | **门控选择**（条件因子） |
| `JUMP` | 1 | `relu(zscore(x) - 3)` | **极端跳变检测** |
| `DECAY` | 1 | `x + 0.8·x[-1] + 0.6·x[-2]` | **衰减叠加**（记忆效应） |
| `DELAY1` | 1 | `x[t-1]` | 滞后因子 |
| `MAX3` | 1 | `max(x[t], x[t-1], x[t-2])` | 近期最大值 |

**核心算子原理**：

```python
# GATE 门控选择：条件因子（类似 if-else）
mask = (condition > 0).float()
return mask * x + (1.0 - mask) * y

# JUMP 极端跳变检测：捕捉异常拉升
z = (x - mean) / (std + 1e-6)
return relu(z - 3.0)   # 只保留 z-score > 3 的极端信号

# DECAY 衰减叠加：给当前值最高权重，历史递减
return x + 0.8 * delay(x, 1) + 0.6 * delay(x, 2)
```

### 3.3 StackVM 栈式虚拟机 (vm.py)

公式 Token 序列通过 **栈式虚拟机** 执行为因子信号：

```mermaid
graph TB
    subgraph VM["StackVM 执行流程"]
        Input["公式 Token 序列<br/>例: [RET, PRESSURE, MUL, DECAY]"]
        Input --> Loop{遍历每个 Token}
        Loop -->|是特征| Push["push 特征张量<br/>feat_tensor[:, token, :]"]
        Loop -->|是算子| Pop["pop N 个操作数<br/>按元数 arity"]
        Pop --> Exec["执行算子函数"]
        Exec --> Push2["push 结果"]
        Push --> Loop
        Push2 --> Loop
        Loop -->|遍历结束| Check{栈中是否<br/>恰好 1 个元素?}
        Check -->|是| Output["返回因子信号<br/>shape: Tokens × Time"]
        Check -->|否| None["返回 None<br/>（公式非法）"]
    end
```

**示例：公式 `[RET, PRESSURE, MUL, DECAY]` 的执行过程**

```
Step 1: token=0(RET)      → stack: [RET_tensor]
Step 2: token=2(PRESSURE) → stack: [RET_tensor, PRESSURE_tensor]
Step 3: token=8(MUL)      → pop 2个 → MUL(RET, PRESSURE) → stack: [RET×PRESSURE]
Step 4: token=15(DECAY)   → pop 1个 → DECAY(RET×PRESSURE) → stack: [最终信号]
结果: 栈中恰好1个元素 → 返回因子信号
```

**容错机制**：
- 栈中操作数不足 → 返回 `None`（公式非法）
- 遇到 NaN/Inf → `nan_to_num` 清洗
- 任意异常 → 返回 `None`

### 3.4 特征工程 (factors.py)

#### 3.4.1 基础因子（6维）- FeatureEngineer

```mermaid
graph LR
    subgraph Raw["原始数据"]
        R1[close/open/high/low]
        R2[volume]
        R3[liquidity/fdv]
    end
    subgraph Factors["6维基础因子"]
        F1["RET<br/>log(close/close[-1])"]
        F2["LIQ_SCORE<br/>clamp(liq/fdv×4, 0, 1)"]
        F3["PRESSURE<br/>tanh((close-open)/(high-low)×3)"]
        F4["FOMO<br/>成交量二阶加速度"]
        F5["DEV<br/>(close-MA20)/MA20"]
        F6["LOG_VOL<br/>log1p(volume)"]
    end
    Raw --> Factors
```

**各因子计算原理**：

| 因子 | 公式 | 含义 |
|------|------|------|
| `ret` | `log(close / close[-1])` | 对数收益率 |
| `liq_score` | `clamp(liquidity/fdv × 4, 0, 1)` | 流动性/FDV 健康度（越高越健康） |
| `pressure` | `tanh((close-open)/(high-low) × 3)` | 买卖力量不平衡（实体占振幅比例） |
| `fomo` | `Δ(Δvolume)` | 成交量加速度（二阶导，FOMO 情绪） |
| `dev` | `(close - MA20) / MA20` | 价格偏离均值程度（pump 检测） |
| `log_vol` | `log1p(volume)` | 对数成交量（压缩量级） |

#### 3.4.2 鲁棒归一化（关键）

所有因子使用 **MAD（中位数绝对偏差）归一化**，而非 z-score：

```python
def robust_norm(t):
    median = torch.nanmedian(t, dim=1, keepdim=True)[0]
    mad = torch.nanmedian(torch.abs(t - median), dim=1, keepdim=True)[0] + 1e-6
    norm = (t - median) / mad
    return torch.clamp(norm, -5.0, 5.0)
```

**为什么用 MAD 而非 std？** Meme 代币数据噪声极大、异常值多，MAD 对异常值**鲁棒**（不受极端拉升影响），而 std 会被异常值污染。

#### 3.4.3 高级因子（12维）- AdvancedFactorEngineer

在基础 6 维上扩展 6 个高级因子：

| 新增因子 | 公式 | 含义 |
|----------|------|------|
| `vol_cluster` | `sqrt(MA10(ret²))` | 波动率聚集（GARCH 思想） |
| `momentum_rev` | `1 if mom×mom[-1] < 0` | 动量反转检测（二值信号） |
| `rel_strength` | `(RSI14 - 50) / 50` | RSI 相对强弱（归一化到 [-1,1]） |
| `hl_range` | `(high-low) / close` | 高低价振幅 |
| `close_pos` | `(close-low) / (high-low)` | 收盘在区间位置（0=最低，1=最高） |
| `vol_trend` | `(vol - vol[-1]) / vol[-1]` | 成交量趋势变化 |

### 3.5 AlphaGPT 模型架构 (alphagpt.py)

AlphaGPT 是一个 **因果自回归 Transformer**，用于生成公式 Token 序列。融合了多项前沿技术。

#### 3.5.1 模型整体结构

```mermaid
graph TB
    subgraph Model["AlphaGPT 模型"]
        Input["输入 idx<br/>shape: Batch × SeqLen"] --> Emb["Token Embedding<br/>+ Positional Embedding<br/>d_model=64"]
        Emb --> Causal["因果掩码<br/>Causal Mask"]
        Causal --> Blocks["LoopedTransformer<br/>2层 × 3次循环"]
        Blocks --> LN["RMSNorm"]
        LN --> Last["取最后位置 embedding"]
        Last --> MTP["MTPHead<br/>多任务池化头<br/>3个任务头"]
        Last --> Critic["Critic 头<br/>Linear → 1"]
        MTP --> Logits["logits<br/>vocab_size"]
        MTP --> TaskProbs["task_probs"]
        Critic --> Value["value<br/>状态价值"]
    end
```

#### 3.5.2 核心创新组件

**① LoopedTransformer（循环 Transformer 层）**

```mermaid
graph LR
    subgraph Loop["LoopedTransformerLayer (num_loops=3)"]
        X["输入 x"] --> L1["循环1: Attn → FFN"]
        L1 --> L2["循环2: Attn → FFN"]
        L2 --> L3["循环3: Attn → FFN"]
        L3 --> Out["输出 x"]
    end
```

每层内部**循环处理 3 次**（权重共享），模拟"深度思考"，在不增加参数量下增加计算深度：

```python
for _ in range(self.num_loops):  # 3次循环
    x_norm = self.norm1(x)
    attn_out, _ = self.attention(x_norm, x_norm, x_norm)
    x = x + self.dropout(attn_out)      # 残差
    x_norm = self.norm2(x)
    ffn_out = self.ffn(x_norm)
    x = x + self.dropout(ffn_out)       # 残差
```

**② QKNorm（Query-Key 归一化）**

```python
q_norm = F.normalize(q, p=2, dim=-1)  # L2 归一化 Q
k_norm = F.normalize(k, p=2, dim=-1)  # L2 归一化 K
return q_norm * self.scale, k_norm * self.scale
```

防止注意力分数爆炸，稳定训练（源自 ViT-22B 技术）。

**③ RMSNorm（替代 LayerNorm）**

```python
rms = sqrt(mean(x²) + eps)
return (x / rms) * self.weight
```

比 LayerNorm 更高效（无需计算均值），且效果相当。

**④ SwiGLU 激活（替代 ReLU FFN）**

```python
x, gate = self.w(x).chunk(2, dim=-1)
x = x * F.silu(gate)   # Swish 门控
return self.fc(x)
```

SwiGLU = Swish 激活 + GLU 门控，性能优于标准 FFN（源自 LLaMA）。

**⑤ MTPHead（多任务池化头）**

```mermaid
graph TB
    X["last embedding"] --> Router["Task Router<br/>MLP → num_tasks"]
    Router --> Probs["task_probs<br/>softmax"]
    X --> H1["Task Head 1"]
    X --> H2["Task Head 2"]
    X --> H3["Task Head 3"]
    H1 --> Stack["Stack"]
    H2 --> Stack
    H3 --> Stack
    Probs --> Weight["加权求和"]
    Stack --> Weight
    Weight --> Out["weighted logits"]
```

3 个任务头各自输出 logits，由 router 动态加权聚合，实现**多目标学习**。

#### 3.5.3 LoRD 正则化（Newton-Schulz 低秩衰减）

这是 AlphaGPT 的一个重要正则化技术，源自现代大模型训练：

```mermaid
graph TB
    subgraph LoRD["Newton-Schulz 低秩衰减"]
        W["权重矩阵 W"] --> Norm["谱归一化<br/>W = W / ||W||"]
        Norm --> Iter["Newton-Schulz 迭代<br/>Y_{k+1} = 0.5·Y_k·(3I - Y_kᵀ·Y_k)"]
        Iter -->|"5次迭代"| Orth["收敛到正交矩阵<br/>（保留奇异向量）"]
        Orth --> Decay["W -= decay_rate × Y<br/>衰减低秩成分"]
    end
```

**原理**：通过 Newton-Schulz 迭代逼近 SVD，提取权重的**主要奇异方向**（高秩成分），然后衰减这些方向，迫使模型保持**低秩结构**，防止过拟合。

**数学推导**：
- Newton-Schulz 迭代：`Y_{k+1} = 0.5 · Y_k · (3I - Y_kᵀ · Y_k)`
- 该迭代收敛到正交矩阵（保留 W 的奇异向量，奇异值变为 1）
- 衰减操作：`W -= decay_rate · Y`，相当于沿主成分方向施加正则

**StableRankMonitor（稳定秩监控）**：

```python
stable_rank = ||W||_F² / ||W||_2²  # = Σσᵢ² / σ₁²
```

监控模型有效秩，判断是否过拟合（秩过高 = 过拟合风险）。

### 3.6 回测引擎 (backtest.py)

回测引擎将因子信号转化为**含交易成本的净值收益评分**：

```mermaid
graph TB
    Factor["因子信号 factors"] --> Sig["sigmoid → signal<br/>(0~1 概率)"]
    Sig --> Pos["仓位 position<br/>signal > 0.85 且 流动性安全"]
    Pos --> Cost["交易成本<br/>base_fee + 滑点"]
    Cost --> PnL["净 PnL<br/>仓位×收益 - 换手×成本"]
    PnL --> DD["回撤惩罚<br/>大亏损×2.0"]
    DD --> Act["活跃度过滤<br/>交易<5次 → -10分"]
    Act --> Score["最终评分<br/>median(跨代币)"]
```

**关键参数**：
- `trade_size = 1000` USD（每笔交易规模）
- `min_liq = 500000` USD（最低流动性门槛）
- `base_fee = 0.006` （0.6% 基础费率 = Swap + Gas + Jito Tip）
- `signal > 0.85` 才开仓（高阈值过滤）

**滑点模型**：
```python
impact_slippage = trade_size / (liquidity + 1e-9)  # 流动性越小滑点越大
impact_slippage = clamp(impact_slippage, 0, 0.05)   # 上限 5%
total_cost = base_fee + impact_slippage
```

**评分公式**：
```python
score = cum_ret - (big_drawdowns × 2.0)   # 累计收益 - 回撤惩罚
if activity < 5: score = -10.0             # 交易太少无效
final_fitness = median(score)              # 跨代币取中位数（鲁棒）
```

### 3.7 训练引擎 (engine.py) - REINFORCE 强化学习

> **这是整个系统的核心算法。** AlphaGPT 用强化学习训练 Transformer 生成高分离的因子公式。

#### 3.7.1 训练循环

```mermaid
graph TB
    Start([训练开始]) --> Sample["采样 Batch=8192 个公式<br/>自回归生成 12 个 token"]
    Sample --> Exec["StackVM 执行每个公式"]
    Exec --> Check{执行成功?}
    Check -->|失败| R1["reward = -5.0"]
    Check -->|方差太小| R2["reward = -2.0"]
    Check -->|成功| BT["回测评分"]
    BT --> R3["reward = score"]
    R1 --> Adv["优势归一化<br/>adv = (r - mean) / std"]
    R2 --> Adv
    R3 --> Adv
    Adv --> Loss["REINFORCE Loss<br/>loss = -Σ log_prob × adv"]
    Loss --> Opt["AdamW 梯度更新"]
    Opt --> LoRD["LoRD 低秩衰减"]
    LoRD --> Best{新最高分?}
    Best -->|是| Save["更新 best_formula"]
    Best -->|否| Next[下一轮]
    Save --> Next
    Next -->|"TRAIN_STEPS=1000"| End([保存 best_meme_strategy.json])
```

#### 3.7.2 REINFORCE 算法详解

AlphaGPT 使用 **策略梯度法 (Policy Gradient)** 的 REINFORCE 变体：

```python
# 1. 自回归采样公式
inp = torch.zeros((batch_size, 1))  # 起始 token
for _ in range(MAX_FORMULA_LEN):    # 生成 12 个 token
    logits, _, _ = self.model(inp)
    dist = Categorical(logits=logits)
    action = dist.sample()          # 采样动作
    log_probs.append(dist.log_prob(action))  # 记录对数概率
    inp = torch.cat([inp, action], dim=1)    # 自回归

# 2. 执行公式 + 回测打分（计算 reward）
rewards[i] = self.bt.evaluate(formula, ...)

# 3. 优势归一化（baseline 减偏）
adv = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

# 4. 策略梯度 Loss
loss = 0
for t in range(len(log_probs)):
    loss += -log_probs[t] * adv    # 最大化 reward × log_prob
loss = loss.mean()

# 5. 反向传播 + 优化
opt.zero_grad()
loss.backward()
opt.step()
lord_opt.step()  # LoRD 正则
```

**算法本质**：
- **策略** `π(a|s)` = Transformer 输出的 token 分布
- **动作** `a` = 选择的 token（特征或算子）
- **奖励** `r` = 公式回测得分（含惩罚）
- **目标**：最大化 `E[Σ log π(aₜ) · Advantage]`
- **优势归一化** 代替 baseline，减小方差

#### 3.7.3 训练配置

```python
ModelConfig:
    DEVICE = cuda/cpu
    BATCH_SIZE = 8192        # 超大批次（并行探索公式空间）
    TRAIN_STEPS = 1000       # 训练步数
    MAX_FORMULA_LEN = 12     # 公式最大长度（12个token）
    TRADE_SIZE_USD = 1000.0
    MIN_LIQUIDITY = 5000.0
    BASE_FEE = 0.005
```

**Batch=8192 的意义**：每步并行探索 8192 个公式，极大加速策略空间搜索。

#### 3.7.4 奖励设计

| 情况 | 奖励 | 设计意图 |
|------|------|----------|
| 公式非法（栈错误） | `-5.0` | 强惩罚，避免生成垃圾公式 |
| 信号方差太小 | `-2.0` | 避免生成常数公式（无区分度） |
| 正常回测 | `回测得分` | 含收益、回撤、活跃度的综合分 |

---

## 4. 策略管理模块 (strategy_manager)

### 4.1 模块职责

实盘策略执行的核心编排器：周期性加载数据、用训练好的公式对代币打分、风控过滤、下单、持仓管理（止盈止损）。

### 4.2 模块结构

```
strategy_manager/
├── config.py       # 策略参数（仓位、止盈止损阈值）
├── portfolio.py    # 持仓管理（本地 JSON 持久化）
├── risk.py         # 风控引擎（流动性、蜜罐检测）
└── runner.py       # 主循环编排器
```

### 4.3 实盘主循环

```mermaid
graph TB
    Init[初始化<br/>加载公式 + 连接DB + 查余额] --> Loop{主循环}
    Loop --> Stop{STOP 信号?}
    Stop -->|是| Exit([退出])
    Stop -->|否| Sync{距上次同步<br/>>15分钟?}
    Sync -->|是| Pipeline[同步数据管线]
    Sync -->|否| Load[加载数据<br/>limit=300]
    Pipeline --> Load
    Load --> Map[构建 token_map<br/>address→index]
    Map --> Monitor[监控持仓<br/>止盈止损]
    Monitor --> PosCheck{持仓 < 上限?}
    PosCheck -->|是| Scan[扫描入场信号]
    PosCheck -->|否| Sleep[跳过扫描]
    Scan --> Sleep
    Sleep --> Wait[休眠至60秒周期]
    Wait --> Loop
```

### 4.4 入场扫描算法 (scan_for_entries)

```mermaid
graph LR
    A[加载特征张量] --> B[StackVM 执行公式<br/>生成原始信号]
    B --> C[取最新时刻信号<br/>raw_signals[:, -1]]
    C --> D[sigmoid → 概率分数<br/>0~1]
    D --> E[降序排序<br/>高分优先]
    E --> F{遍历候选}
    F --> G{score >= 0.85?}
    G -->|否| H[停止扫描]
    G -->|是| I{已持仓?}
    I -->|是| F
    I -->|否| J[风控检查<br/>流动性+蜜罐]
    J --> K{安全?}
    K -->|否| F
    K -->|是| L[执行买入]
    L --> M{持仓达上限?}
    M -->|是| H
    M -->|否| F
```

### 4.5 持仓监控与退出逻辑 (monitor_positions)

AlphaGPT 采用**多重退出机制**，层层保护：

```mermaid
graph TB
    Pos[遍历持仓] --> Price[获取实时价格]
    Price --> PnL[计算 PnL%]
    PnL --> SL{PnL <= -5%?}
    SL -->|是| Sell1[止损全平<br/>StopLoss]
    SL -->|否| TP{PnL >= 10%<br/>且未翻倍出本?}
    TP -->|是| Sell2[止盈50%<br/>Moonbag 留利润奔跑]
    TP -->|否| DD{最大涨幅>5%<br/>且回撤>3%?}
    DD -->|是| Sell3[移动止盈全平<br/>TrailingStop]
    DD -->|否| AI{AI 信号<br/>< 0.45?}
    AI -->|是| Sell4[AI 退出全平<br/>AI_Signal]
    AI -->|否| Hold[继续持有]
```

**退出策略参数**：

| 退出类型 | 触发条件 | 动作 | 设计意图 |
|----------|----------|------|----------|
| 止损 | PnL ≤ -5% | 全平 | 严格风控，截断亏损 |
| 止盈1 | PnL ≥ 10% | 平50% | **翻倍出本**，剩余让利润奔跑 |
| 移动止盈 | 最大涨幅>5% 且 回撤>3% | 全平 | 锁定利润，防回撤 |
| AI退出 | AI分数 < 0.45 | 全平 | 因子信号转弱主动退出 |

### 4.6 策略配置参数

```python
StrategyConfig:
    MAX_OPEN_POSITIONS = 3       # 最大同时持仓数
    ENTRY_AMOUNT_SOL = 2.0       # 单笔投入 2 SOL
    STOP_LOSS_PCT = -0.05        # 止损线 -5%
    TAKE_PROFIT_Target1 = 0.10   # 止盈线 +10%
    TP_Target1_Ratio = 0.5       # 止盈卖出 50%
    TRAILING_ACTIVATION = 0.05   # 移动止盈激活涨幅 5%
    TRAILING_DROP = 0.03         # 移动止盈回撤阈值 3%
    BUY_THRESHOLD = 0.85         # 买入信号阈值
    SELL_THRESHOLD = 0.45        # AI 卖出信号阈值
```

### 4.7 持仓管理 (portfolio.py)

持仓状态以 JSON 持久化到本地，包含完整的持仓生命周期数据：

```python
Position:
    token_address: str        # 代币地址
    symbol: str               # 代币符号
    entry_price: float        # 入场价格
    entry_time: float         # 入场时间戳
    amount_held: float        # 当前持有量
    initial_cost_sol: float   # 初始投入 SOL
    highest_price: float      # 历史最高价（用于移动止盈）
    is_moonbag: bool          # 是否已翻倍出本
```

### 4.8 风控引擎 (risk.py)

```mermaid
graph LR
    Token[代币地址] --> L1{流动性 >= 5000?}
    L1 -->|否| Reject[拒绝<br/>流动性不足]
    L1 -->|是| Quote[Jupiter 询价<br/>代币→SOL]
    Quote --> L2{报价成功?}
    L2 -->|否| Honeypot[拒绝<br/>蜜罐嫌疑]
    L2 -->|是| Safe[通过<br/>可交易]
```

**风控双重检查**：
1. **流动性检查**：`liquidity >= 5000 USD`，确保能进出
2. **蜜罐检测**：通过 Jupiter 反向询价（代币→SOL）验证是否可卖出，若失败则判定蜜罐

---

## 5. 交易执行模块 (execution)

### 5.1 模块结构

```
execution/
├── config.py        # 执行配置（RPC、私钥、滑点）
├── rpc_handler.py   # Solana RPC 封装
├── jupiter.py       # Jupiter 聚合器（报价+下单）
├── trader.py        # 交易封装（买/卖）
└── utils.py         # 工具函数（精度查询）
```

### 5.2 交易执行流程

```mermaid
graph TB
    subgraph Buy["买入流程"]
        B1[查询 SOL 余额] --> B2{余额充足?}
        B2 -->|否| BFail[失败]
        B2 -->|是| B3[SOL→Token<br/>Jupiter 报价]
        B3 --> B4[获取 swap 交易]
        B4 --> B5[反序列化+签名<br/>VersionedTransaction]
        B5 --> B6[发送+确认<br/>RPC send_and_confirm]
        B6 --> B7[更新持仓<br/>用报价预估记账]
    end

    subgraph Sell["卖出流程"]
        S1[查询 Token 余额<br/>get_token_accounts_by_owner] --> S2[计算卖出量<br/>balance × percentage]
        S2 --> S3[Token→SOL<br/>Jupiter 报价]
        S3 --> S4[获取 swap 交易]
        S4 --> S5[签名+发送]
        S5 --> S6[更新持仓<br/>减少持有量]
    end
```

### 5.3 Jupiter 聚合器 (jupiter.py)

封装 Jupiter V6 API，实现最优路由聚合交易：

```python
# 报价流程
get_quote(input_mint, output_mint, amount, slippage_bps)
  → GET https://quote-api.jup.ag/v6/quote

# 下单流程
get_swap_tx(quote_response)
  → POST https://quote-api.jup.ag/v6/swap
  → 返回 base64 编码的 VersionedTransaction

# 签名
deserialize_and_sign(b64_tx)
  → VersionedTransaction.from_bytes()
  → keypair.sign_message(message.to_bytes())
  → VersionedTransaction.populate(message, [signature])
```

**关键配置**：
- `DEFAULT_SLIPPAGE_BPS = 200`（2% 默认滑点）
- `wrapAndUnwrapSol = True`（自动包装/解包 wSOL）
- `prioritizationFeeLamports = "auto"`（自动优先费，抢交易排序）

### 5.4 精度处理 (utils.py)

```python
async def get_mint_decimals(mint_str, client):
    # SOL 固定 9 位
    if mint_str == SOL_MINT: return 9
    # 查询链上 Mint 账户
    resp = await client.get_account_info_json_parsed(pubkey)
    return resp.value.data.parsed['info']['decimals']  # 通常 6
```

链上金额（raw units）与 UI 金额的转换：`UI_amount = raw_amount / (10 ** decimals)`

---

## 6. 看板模块 (dashboard)

### 6.1 Streamlit 看板

基于 Streamlit 的实时监控看板，展示持仓、市场、日志：

```mermaid
graph LR
    subgraph Dashboard["Streamlit 看板"]
        Sidebar[侧边栏<br/>钱包余额<br/>刷新按钮<br/>紧急止损]
        C1[持仓数] --> C2[总投入]
        C2 --> C3[未实现PnL]
        C3 --> C4[当前策略]
        Tab1[Tab1: 持仓表格<br/>+ PnL柱状图]
        Tab2[Tab2: 市场扫描<br/>流动性vs成交量散点图]
        Tab3[Tab3: 系统日志]
    end
```

### 6.2 数据来源

- **持仓数据**：读取 `portfolio_state.json`
- **市场数据**：SQL 查询最新 ohlcv 快照
- **钱包余额**：Solana RPC 查询
- **策略信息**：读取 `best_meme_strategy.json`
- **日志**：读取 `strategy.log` 尾部 20 行

### 6.3 紧急止损机制

看板写入 `STOP_SIGNAL` 文件，策略主循环每轮检查该文件，实现**优雅停机**：

```python
def _stop_requested(self):
    if not os.path.exists(self.stop_signal_path): return False
    signal = open(self.stop_signal_path).read().strip().upper()
    return signal in {"", "STOP", "STOPPED"}
```

---

## 7. 关键算法原理详解

### 7.1 因子公式生成与执行全链路

```mermaid
graph LR
    subgraph 生成["公式生成（训练时）"]
        G1[Transformer<br/>自回归采样] --> G2[Token 序列<br/>长度12]
    end
    subgraph 执行["公式执行"]
        E1[StackVM<br/>栈式虚拟机] --> E2[特征+算子<br/>组合计算]
        E2 --> E3[因子信号<br/>Tokens×Time]
    end
    subgraph 评估["公式评估"]
        A1[回测引擎] --> A2[含成本净值收益]
        A2 --> A3[回撤惩罚+活跃度]
        A3 --> A4[中位数评分]
    end
    subgraph 优化["公式优化"]
        O1[REINFORCE<br/>策略梯度] --> O2[优势归一化]
        O2 --> O3[AdamW 更新]
        O3 --> O4[LoRD 正则]
    end
    生成 --> 执行 --> 评估 --> 优化
    优化 -.->|更新参数| 生成
```

### 7.2 强化学习训练数学框架

**目标函数**（策略梯度定理）：

$$\nabla J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot A \right]$$

其中：
- $\pi_\theta(a_t | s_t)$ = Transformer 在状态 $s_t$ 下选择 token $a_t$ 的概率
- $A$ = 优势函数（归一化后的回测得分）
- $T$ = 公式长度（12）

**Loss 实现**：

$$\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{t=1}^{T} \log \pi_\theta(a_t^{(i)} | s_t^{(i)}) \cdot \hat{A}^{(i)}$$

其中 $\hat{A}^{(i)} = \frac{r^{(i)} - \bar{r}}{\sigma_r + \epsilon}$ 是 batch 内归一化的优势。

### 7.3 Newton-Schulz 低秩衰减数学

**目标**：计算权重矩阵 $W$ 的正交近似 $Y$（保留奇异向量，奇异值归一化为1）。

**迭代公式**：

$$Y_{k+1} = \frac{1}{2} Y_k (3I - Y_k^\top Y_k)$$

**收敛性**：当 $W$ 归一化后（谱范数 ≤ 1），该迭代二次收敛到 $W$ 的极分解正交部分。

**衰减更新**：

$$W \leftarrow W - \lambda \cdot Y$$

其中 $\lambda = 10^{-3}$ 是衰减率，衰减沿主奇异方向，迫使权重趋向低秩。

### 7.4 回测评分公式

**单代币净值收益**：

$$\text{net\_pnl}_t = \text{position}_t \cdot r_t - |\text{position}_t - \text{position}_{t-1}| \cdot (f_{\text{base}} + s_{\text{impact}})$$

其中：
- $\text{position}_t = \mathbb{1}[\text{sigmoid}(f_t) > 0.85] \cdot \mathbb{1}[\text{liq}_t > 5\times10^5]$
- $s_{\text{impact}} = \min\left(\frac{\text{trade\_size}}{\text{liq}_t}, 0.05\right)$

**综合评分**：

$$\text{score} = \text{cum\_ret} - 2.0 \cdot \text{count}(\text{net\_pnl} < -0.05)$$

$$\text{final\_fitness} = \text{median}_{\text{tokens}}(\text{score})$$

### 7.5 鲁棒归一化（MAD）

$$\tilde{x} = \text{clamp}\left(\frac{x - \text{median}(x)}{\text{MAD}(x) + \epsilon}, -5, 5\right)$$

其中 $\text{MAD}(x) = \text{median}(|x - \text{median}(x)|)$。

**优势**：相比 z-score（用均值和标准差），MAD 对异常值完全鲁棒——Meme 代币的极端拉升不会污染归一化。

---

## 8. 数据流转全景图

```mermaid
graph TB
    subgraph External["外部服务"]
        BE[Birdeye API]
        DS[DexScreener]
        Jup[Jupiter V6]
        RPC[Solana RPC<br/>QuickNode]
        DB[(PostgreSQL<br/>TimescaleDB)]
    end

    subgraph Pipeline["数据管线"]
        P1[DataManager] --> P2[过滤候选代币]
        P2 --> P3[并发拉取OHLCV]
        P3 --> P4[批量写入DB]
    end

    subgraph Training["训练流程（离线）"]
        T1[CryptoDataLoader<br/>DB→张量] --> T2[FeatureEngineer<br/>6维因子]
        T2 --> T3[AlphaGPT<br/>生成公式]
        T3 --> T4[StackVM<br/>执行公式]
        T4 --> T5[Backtest<br/>回测评分]
        T5 --> T6[REINFORCE<br/>策略梯度更新]
        T6 --> T3
        T5 --> T7["best_meme_strategy.json"]
    end

    subgraph Live["实盘流程（在线）"]
        L1[StrategyRunner<br/>主循环] --> L2[加载公式+数据]
        L2 --> L3[StackVM 推理<br/>打分Top300]
        L3 --> L4[RiskEngine<br/>风控过滤]
        L4 --> L5[SolanaTrader<br/>买卖执行]
        L5 --> L6[PortfolioManager<br/>持仓管理]
        L6 --> L7["portfolio_state.json"]
    end

    subgraph UI["看板"]
        U1[Streamlit] --> U2[持仓/PnL]
        U1 --> U3[市场扫描]
        U1 --> U4[紧急止损]
    end

    BE --> P1
    DS --> P1
    DB --> T1
    DB --> L2
    P4 --> DB
    T7 --> L1
    L7 --> U1
    DB --> U1
    L5 --> Jup
    L5 --> RPC
    U4 -->|"STOP_SIGNAL文件"| L1
```

---

## 总结：AlphaGPT 的核心创新

| 创新点 | 传统方法 | AlphaGPT 方法 | 价值 |
|--------|----------|---------------|------|
| **策略生成** | 人工写因子 | Transformer 自回归生成公式 token | 自动化因子挖掘 |
| **策略形式** | 黑盒模型 | 栈式虚拟机可解释公式 | 可解释、可验证 |
| **训练范式** | 监督学习拟合价格 | REINFORCE 强化学习 + 回测奖励 | 直接优化交易目标 |
| **归一化** | z-score | MAD 鲁棒归一化 | 抗 Meme 极端噪声 |
| **正则化** | Dropout/L2 | Newton-Schulz 低秩衰减 | 防过拟合 + 监控有效秩 |
| **Transformer** | 标准层 | Looped + QKNorm + RMSNorm + SwiGLU | 前沿技术融合 |
| **退出机制** | 单一止损 | 止损+止盈+移动止盈+AI退出四重保护 | 多层风控 |
| **执行层** | 策略耦合 | 独立分层（信号→风控→执行） | 清晰解耦 |

**一句话总结**：AlphaGPT = **Transformer 生成公式 + StackVM 执行 + 回测评分 + REINFORCE 优化 + 链上执行风控**，把"策略研究"和"交易执行"清晰分层，是它最值得借鉴的工程设计。

---

*本文档基于 AlphaGPT 源码分析生成，覆盖 data_pipeline / model_core / strategy_manager / execution / dashboard 五大模块的全部核心算法。*
