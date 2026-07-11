import aiohttp
from loguru import logger
from .base import DataProvider
from ..config import Config

class DexScreenerProvider(DataProvider):
    """DexScreener 数据源（备用）。

    DexScreener 无需 API Key，可作为 Birdeye 不可用时的降级方案。
    局限：不提供 OHLCV 历史数据，仅用于代币发现。
    """

    def __init__(self):
        self.base_url = "https://api.dexscreener.com/latest/dex"

    async def get_trending_tokens(self, limit=50):
        """通过搜索接口获取 Solana 链上的热门代币。

        DexScreener 无 trending 接口，使用 search?q=SOL 获取 SOL 相关交易对，
        筛选 chainId=solana，按流动性降序取 top N。
        """
        url = f"https://api.dexscreener.com/latest/dex/search?q=SOL"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        logger.error(f"DexScreener search error: {resp.status}")
                        return []
                    data = await resp.json()
                    pairs = data.get('pairs', [])

            best_pairs = {}
            for p in pairs:
                if p.get('chainId') != Config.CHAIN:
                    continue
                base_addr = p['baseToken']['address']
                liq = float(p.get('liquidity', {}).get('usd', 0))

                if base_addr not in best_pairs or liq > best_pairs[base_addr]['liquidity']:
                    best_pairs[base_addr] = {
                        'address': base_addr,
                        'symbol': p['baseToken']['symbol'],
                        'name': p['baseToken']['name'],
                        'liquidity': liq,
                        'fdv': float(p.get('fdv', 0) or 0),
                        'decimals': 6,
                    }

            sorted_tokens = sorted(best_pairs.values(), key=lambda x: x['liquidity'], reverse=True)
            result = sorted_tokens[:limit]
            logger.info(f"DexScreener: found {len(result)} trending tokens on {Config.CHAIN}")
            return result

        except Exception as e:
            logger.error(f"DexScreener get_trending_tokens error: {e}")
            return []

    async def get_token_details_batch(self, session, addresses):
        valid_data = []
        chunk_size = 30

        for i in range(0, len(addresses), chunk_size):
            chunk = addresses[i:i+chunk_size]
            addr_str = ",".join(chunk)
            url = f"{self.base_url}/tokens/{addr_str}"

            try:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        pairs = data.get('pairs', [])

                        best_pairs = {}
                        for p in pairs:
                            if p['chainId'] != Config.CHAIN: continue
                            base_addr = p['baseToken']['address']
                            liq = float(p.get('liquidity', {}).get('usd', 0))

                            if base_addr not in best_pairs or liq > best_pairs[base_addr]['liquidity']:
                                best_pairs[base_addr] = {
                                    'address': base_addr,
                                    'symbol': p['baseToken']['symbol'],
                                    'name': p['baseToken']['name'],
                                    'liquidity': liq,
                                    'fdv': float(p.get('fdv', 0)),
                                    'decimals': 6 # 默认
                                }
                        valid_data.extend(best_pairs.values())
            except Exception as e:
                logger.error(f"DexScreener batch error: {e}")

        return valid_data

    async def get_token_history(self, session, address, days):
        """DexScreener 不提供 OHLCV 历史数据。

        返回空列表，调用方应使用 Birdeye Provider 获取历史行情。
        """
        logger.warning(f"DexScreener does not support OHLCV history for {address}, use Birdeye instead.")
        return []