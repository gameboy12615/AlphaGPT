"""AlphaGPT 日志配置模块。

使用 loguru 配置统一的日志输出：
- 控制台：彩色格式，便于开发调试
- 文件：写入 strategy.log，10MB 轮转，保留 7 天

使用方式：在入口脚本中导入即可生效
    import logging_config  # noqa: F401
"""

import sys
from loguru import logger

# 移除默认 handler
logger.remove()

# 控制台输出（彩色）
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True,
)

# 文件输出（strategy.log，10MB 轮转，保留 7 天）
logger.add(
    "strategy.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    level="DEBUG",
    rotation="10 MB",
    retention="7 days",
    encoding="utf-8",
)
