# AlphaGPT 项目记忆

## 项目概述
- Solana Meme 生态的"因子挖掘 + 实盘执行"加密量化系统
- 核心链路：数据抓取 → 特征工程 → Transformer 生成公式 → StackVM 执行 → 回测评分 → REINFORCE 优化 → 链上执行
- 5 大模块：data_pipeline / model_core / strategy_manager / execution / dashboard

## 项目结构
- Python 3.10+，PyTorch，PostgreSQL/TimescaleDB，Solana，Jupiter，Streamlit
- 入口脚本：`train.py`（训练）、`strategy_manager/runner.py`（实盘）、`dashboard/app.py`（看板）
- 日志配置：`logging_config.py`（导入即生效，写入 strategy.log）

## 关键配置
- 环境变量模板：`.env.example`（DB_USER/DB_PASSWORD/DB_HOST/DB_NAME/BIRDEYE_API_KEY/QUICKNODE_RPC_URL/SOLANA_PRIVATE_KEY/JUPITER_API_KEY）
- vocab 已扩展至 12 特征 + 12 算子 = 24 token
- best_meme_strategy.json 含 version 字段（v2 = 12维因子）

## 技术决策
- vocab 扩展为破坏性变更，通过 version 字段兼容旧模型
- Actor-Critic 默认开启（use_actor_critic=True），可回退 vanilla REINFORCE
- Jupiter API 使用 lite-api.jup.ag/swap/v1（免费层），可通过 JUPITER_API_KEY 切换付费层
- DexScreener 仅用于 token 发现，不支持 OHLCV 历史
- fetcher.py 和 processor.py 已标记 deprecated

## 测试
- pytest 框架已搭建，tests/ 目录含 4 个测试文件
- test_portfolio.py 9 个测试全部通过
- test_vm/test_factors/test_backtest 需 torch 依赖

## 已知限制
- times.py 和 lord/experiment.py 是独立实验脚本，不参与主流程
- BATCH_SIZE=8192 在 8GB GPU 上可行，12维因子后需监控显存
