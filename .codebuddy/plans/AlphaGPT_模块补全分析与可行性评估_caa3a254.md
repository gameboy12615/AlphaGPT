---
name: AlphaGPT 模块补全分析与可行性评估
overview: 基于 ALPHAGPT_PRINCIPLE_ANALYSIS.md 原理文档，对比当前代码库实现状态，识别需要补全的模块并评估可行性。分析覆盖 5 大模块（data_pipeline / model_core / strategy_manager / execution / dashboard）及基础设施。
todos:
  - id: infra-setup
    content: 创建 .env.example 模板、.gitignore、logging_config.py，并为 model_core/data_pipeline/execution/dashboard 补全 __init__.py
    status: completed
  - id: train-entry
    content: 创建根目录 train.py 训练入口脚本，集成日志配置
    status: completed
    dependencies:
      - infra-setup
  - id: stub-completion
    content: 补全 DexScreener Provider 的 get_trending_tokens() 和 get_token_history()，补全 rpc_handler.get_token_balance()，标记 fetcher.py 和 processor.py 为 deprecated
    status: completed
    dependencies:
      - infra-setup
  - id: test-framework
    content: 搭建 pytest 测试框架，为 StackVM、FeatureEngineer、MemeBacktest、PortfolioManager 编写单元测试
    status: completed
    dependencies:
      - infra-setup
  - id: advanced-integration
    content: 将 AdvancedFactorEngineer(12维) 集成到训练流程，同步扩展 vocab 和 data_loader，并升级 engine.py 为 Actor-Critic 训练
    status: completed
    dependencies:
      - stub-completion
  - id: jupiter-update
    content: 验证并更新 Jupiter API 端点，确保报价和下单链路可用
    status: completed
    dependencies:
      - stub-completion
---

## 用户需求

根据 AlphaGPT 原理文档（ALPHAGPT_PRINCIPLE_ANALYSIS.md），逐模块对比原理描述与实际代码实现，识别需要补全的模块并评估可行性。

## 产品概述

AlphaGPT 是一套面向 Solana Meme 生态的"因子挖掘 + 实盘执行"加密量化系统。核心链路为：数据抓取入库 → 特征工程 → Transformer 生成公式 token → StackVM 执行 → 回测评分 → REINFORCE 强化学习优化 → 链上执行风控。经全量代码审计，核心算法链路（8个主流程步骤）已完整实现，但存在基础设施缺失、Stub 代码未补全、高级功能未集成、测试覆盖为零等问题。

## 核心补全内容

### 一、基础设施缺失（阻断首次运行）

- 缺少 `.env.example` 模板：用户不知道需配置 DB_USER / DB_PASSWORD / DB_HOST / DB_NAME / BIRDEYE_API_KEY / QUICKNODE_RPC_URL / SOLANA_PRIVATE_KEY 等 8 个环境变量
- 4 个模块目录缺少 `__init__.py`（model_core / data_pipeline / execution / dashboard），仅 strategy_manager 有
- loguru 被全局使用但无文件日志配置，dashboard 读 strategy.log 但无人写入
- 无 `.gitignore` 保护运行时文件（portfolio_state.json / best_meme_strategy.json / STOP_SIGNAL / training_history.json / strategy.log）
- 无根目录训练入口脚本

### 二、Stub 与死代码（功能缺口）

- `data_pipeline/providers/dexscreener.py`：get_trending_tokens() 和 get_token_history() 返回空列表 `[]`，是原理文档描述的"备用数据源"但未实现
- `execution/rpc_handler.py`：get_token_balance() 第19行是 `pass`（虽 trader.py 绕过了它，但接口不完整）
- `data_pipeline/fetcher.py`：旧版 BirdeyeFetcher，返回 8 字段元组与 db_manager 的 10 字段 schema 不匹配，已被 providers/birdeye.py 取代
- `data_pipeline/processor.py`：DataProcessor 定义完整但从未被任何模块调用

### 三、高级功能未集成（原理文档描述但代码未打通）

- AdvancedFactorEngineer（12维因子）已在 factors.py 中完整定义，但 vocab.py 仅注册 6 个特征 token，data_loader.py 使用 FeatureEngineer（6维），12维高级因子从未进入训练流程
- AlphaGPT 模型的 Critic 头（head_critic）已定义并输出 value，但 engine.py 使用 vanilla REINFORCE（优势 = 归一化 reward），未实现 Actor-Critic（用 critic value 计算 TD 误差）
- Jupiter API 端点使用 `https://quote-api.jup.ag/v6`，Jupiter 已迁移至新端点

### 四、质量与测试

- 整个项目零测试文件
- 无 best_meme_strategy.json（需训练生成，仓库不提供）

## 技术栈

- 语言：Python 3.10+
- 深度学习：PyTorch（Transformer + REINFORCE 强化学习）
- 数据库：PostgreSQL + TimescaleDB（asyncpg 异步驱动）
- 区块链：Solana（solana-py + solders）+ Jupiter 聚合器
- 数据源：Birdeye API（主力）+ DexScreener API（备用）
- 看板：Streamlit + Plotly
- 日志：loguru
- 配置：python-dotenv

## 实现方案

### 补全优先级与可行性评估

| 优先级 | 补全项 | 可行性 | 工作量 | 风险 |
| --- | --- | --- | --- | --- |
| P0 | .env.example + __init__.py + 日志配置 + .gitignore | 高 | 小 | 无 |
| P0 | 训练入口脚本 train.py | 高 | 小 | 无 |
| P1 | DexScreener Provider 补全 | 高 | 中 | API 变动 |
| P1 | rpc_handler.get_token_balance() 补全 | 高 | 小 | 无 |
| P1 | 清理死代码（fetcher.py / processor.py） | 高 | 小 | 需确认无引用 |
| P2 | AdvancedFactorEngineer 集成到训练流程 | 中 | 大 | vocab 扩展影响全链路 |
| P2 | Actor-Critic 训练升级 | 中 | 中 | 需调参验证 |
| P2 | Jupiter API 端点更新 | 高 | 小 | 需验证新端点 |
| P3 | 单元测试框架搭建 | 高 | 中 | 无 |


### 关键技术决策

**1. AdvancedFactorEngineer 集成方案**
原理文档描述了 12 维高级因子（vol_cluster / momentum_rev / rel_strength / hl_range / close_pos / vol_trend），代码已在 factors.py 完整实现。集成需同步修改：

- `vocab.py`：FEATURE_NAMES 从 6 个扩展到 12 个（token ID 0-11 为特征，12-23 为算子）
- `data_loader.py`：将 `FeatureEngineer.compute_features()` 替换为 `AdvancedFactorEngineer.compute_advanced_features()`
- `model_core/config.py`：INPUT_DIM 自动跟随 vocab 变化
- **风险**：vocab 扩展后，已训练的 best_meme_strategy.json 不兼容（token 含义变化），需重新训练

**2. Actor-Critic 升级方案**
alphagpt.py 的 `head_critic` 已输出 value（状态价值估计），engine.py 忽略了它。升级方案：

- 优势函数从 `(rewards - rewards.mean()) / (rewards.std() + 1e-5)` 改为 `rewards - value.detach()`（或 GAE）
- 增加 Critic Loss：`MSE(value, rewards.detach())`
- 总 Loss = `policy_loss + 0.5 * critic_loss`
- **权衡**：Actor-Critic 方差更小、收敛更快，但需调 critic 学习率和 loss 权重

**3. DexScreener Provider 补全方案**
DexScreener API（`https://api.dexscreener.com/latest/dex`）无需 API Key，可作为 Birdeye 不可用时的降级方案。需实现：

- `get_trending_tokens()`：调用 `/tokens/solana` 获取 Solana 链代币列表，解析 pairs 数据提取 address/symbol/liquidity/fdv
- `get_token_history()`：DexScreener 不提供 OHLCV 历史，需降级为从 pairs 实时快照推断（或标记为不支持，仅用于 token 发现）

**4. 日志配置方案**
在根目录创建 `logging_config.py`，使用 loguru 的 `add()` 配置文件输出：

- 写入 `strategy.log`（rotation=10MB，retention=7天）
- 格式：`{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}`
- runner.py / engine.py / data_manager.py 导入即生效

## 实现注意事项

- **vocab 扩展的破坏性**：修改 FEATURE_NAMES 会使所有已训练模型失效，需在 best_meme_strategy.json 中增加版本号字段
- **Jupiter 端点验证**：Jupiter 已从 v6 迁移至新 API（`https://lite-api.jup.ag/`），需实际测试确认
- **processor.py 清理前确认**：虽然当前无引用，但可能被外部脚本使用，建议先标记 deprecated 而非直接删除
- **BATCH_SIZE=8192 的显存需求**：当前模型 d_model=64、2层 Transformer，8192 batch 在 8GB GPU 上可行；集成 12 维因子后特征张量增大，需监控显存

## 架构设计

```mermaid
graph TB
    subgraph 已完成["已完成（核心链路）"]
        A1[data_pipeline<br/>Birdeye抓取+DB入库] --> A2[model_core<br/>Transformer+REINFORCE]
        A2 --> A3[strategy_manager<br/>信号+风控+持仓]
        A3 --> A4[execution<br/>Jupiter+Solana RPC]
        A4 --> A5[dashboard<br/>Streamlit看板]
    end

    subgraph 需补全["需补全模块"]
        B1[基础设施<br/>.env/__init__/日志/.gitignore]
        B2[Stub补全<br/>DexScreener+rpc_handler]
        B3[死代码清理<br/>fetcher+processor]
        B4[高级集成<br/>12维因子+Actor-Critic]
        B5[测试框架<br/>pytest单元测试]
    end

    B1 -.->|赋能| A1
    B1 -.->|赋能| A2
    B2 -.->|降级方案| A1
    B4 -.->|增强| A2
    B5 -.->|保障| A2
    B5 -.->|保障| A3
```

## 目录结构

```
AlphaGPT/
├── .env.example                    # [NEW] 环境变量模板，列出全部8个必需变量及说明
├── .gitignore                      # [NEW] 忽略运行时文件（.env/portfolio_state.json/best_meme_strategy.json等）
├── train.py                        # [NEW] 根目录训练入口脚本，调用 AlphaEngine.train()
├── logging_config.py               # [NEW] loguru 日志配置，文件输出到strategy.log
├── data_pipeline/
│   ├── __init__.py                 # [NEW] 包初始化
│   ├── providers/
│   │   ├── __init__.py             # [NEW] 包初始化
│   │   └── dexscreener.py          # [MODIFY] 补全 get_trending_tokens() 和 get_token_history()
│   ├── fetcher.py                  # [MODIFY] 标记 deprecated，添加弃用警告
│   └── processor.py                # [MODIFY] 标记 deprecated，添加弃用警告
├── model_core/
│   ├── __init__.py                 # [NEW] 包初始化
│   ├── vocab.py                    # [MODIFY] FEATURE_NAMES 扩展至12个（可选，P2）
│   ├── data_loader.py              # [MODIFY] 切换至 AdvancedFactorEngineer（可选，P2）
│   └── engine.py                   # [MODIFY] 集成 Actor-Critic 训练（可选，P2）
├── execution/
│   ├── __init__.py                 # [NEW] 包初始化
│   └── rpc_handler.py              # [MODIFY] 补全 get_token_balance() 实现
├── dashboard/
│   ├── __init__.py                 # [NEW] 包初始化
├── tests/                          # [NEW] 测试目录
│   ├── __init__.py
│   ├── test_vm.py                  # [NEW] StackVM 单元测试
│   ├── test_factors.py             # [NEW] 特征工程单元测试
│   ├── test_backtest.py            # [NEW] 回测引擎单元测试
│   └── test_portfolio.py           # [NEW] 持仓管理单元测试
```

## Agent Extensions

### SubAgent

- **code-explorer**
- Purpose: 在实施阶段深入验证模块间依赖关系，确认死代码清理安全性（fetcher.py / processor.py 是否被外部引用），以及 vocab 扩展对全链路的影响范围
- Expected outcome: 产出完整的依赖影响分析报告，确保修改不引入回归