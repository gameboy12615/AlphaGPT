"""AlphaGPT 训练入口脚本。

使用方式:
    python train.py                  # 默认训练（含 LoRD 正则化）
    python train.py --no-lord        # 禁用 LoRD 正则化
    python train.py --steps 500      # 自定义训练步数
    python train.py --batch 4096     # 自定义批次大小

训练完成后生成:
    - best_meme_strategy.json   最优公式
    - training_history.json     训练历史
"""

import argparse
import logging_config  # noqa: F401  初始化日志配置
from loguru import logger

from model_core.config import ModelConfig
from model_core.engine import AlphaEngine


def parse_args():
    parser = argparse.ArgumentParser(description="AlphaGPT 因子挖掘训练")
    parser.add_argument(
        "--no-lord",
        action="store_true",
        help="禁用 Newton-Schulz 低秩衰减正则化",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=f"训练步数 (默认: {ModelConfig.TRAIN_STEPS})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help=f"批次大小 (默认: {ModelConfig.BATCH_SIZE})",
    )
    parser.add_argument(
        "--lord-decay",
        type=float,
        default=1e-3,
        help="LoRD 衰减率 (默认: 1e-3)",
    )
    parser.add_argument(
        "--lord-iterations",
        type=int,
        default=5,
        help="Newton-Schulz 迭代次数 (默认: 5)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 覆盖配置
    if args.steps is not None:
        ModelConfig.TRAIN_STEPS = args.steps
    if args.batch is not None:
        ModelConfig.BATCH_SIZE = args.batch

    use_lord = not args.no_lord

    logger.info("=" * 60)
    logger.info("AlphaGPT Training Pipeline")
    logger.info(f"  Device:          {ModelConfig.DEVICE}")
    logger.info(f"  Batch Size:      {ModelConfig.BATCH_SIZE}")
    logger.info(f"  Train Steps:     {ModelConfig.TRAIN_STEPS}")
    logger.info(f"  Formula Length:  {ModelConfig.MAX_FORMULA_LEN}")
    logger.info(f"  LoRD:            {'ON' if use_lord else 'OFF'}")
    if use_lord:
        logger.info(f"  LoRD Decay:      {args.lord_decay}")
        logger.info(f"  LoRD Iterations: {args.lord_iterations}")
    logger.info("=" * 60)

    engine = AlphaEngine(
        use_lord_regularization=use_lord,
        lord_decay_rate=args.lord_decay,
        lord_num_iterations=args.lord_iterations,
    )
    engine.train()


if __name__ == "__main__":
    main()
