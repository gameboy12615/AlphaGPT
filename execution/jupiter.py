import os
import aiohttp
import base64
from loguru import logger
from solders.transaction import VersionedTransaction
from .config import ExecutionConfig

class JupiterAggregator:
    """Jupiter Swap API 聚合器。

    API 端点已从旧的 quote-api.jup.ag/v6 迁移至新的 lite-api.jup.ag/swap/v1。
    - 免费层: https://lite-api.jup.ag/swap/v1 (无需 API Key，有速率限制)
    - 付费层: https://api.jup.ag/swap/v1 (需要 API Key，高速率限制)

    可通过环境变量 JUPITER_API_KEY 切换至付费层。
    """

    def __init__(self):
        api_key = os.getenv("JUPITER_API_KEY", "")
        if api_key:
            self.base_url = "https://api.jup.ag/swap/v1"
            self._headers = {"Authorization": f"Bearer {api_key}"}
        else:
            self.base_url = "https://lite-api.jup.ag/swap/v1"
            self._headers = {}
        self.session = None

    async def _get_session(self):
        if self.session is None:
            self.session = aiohttp.ClientSession(headers=self._headers)
        return self.session

    async def get_quote(self, input_mint, output_mint, amount_integer, slippage_bps=None):
        session = await self._get_session()
        slippage = slippage_bps if slippage_bps else ExecutionConfig.DEFAULT_SLIPPAGE_BPS
        url = f"{self.base_url}/quote"
        params = {
            "inputMint": input_mint,
            "outputMint": output_mint,
            "amount": str(amount_integer),
            "slippageBps": str(slippage),
            "onlyDirectRoutes": "false",
        }
        async with session.get(url, params=params) as resp:
            if resp.status != 200:
                text = await resp.text()
                logger.error(f"Jupiter Quote Error: {text}")
                return None
            return await resp.json()

    async def get_swap_tx(self, quote_response):
        session = await self._get_session()
        url = f"{self.base_url}/swap"
        payload = {
            "quoteResponse": quote_response,
            "userPublicKey": ExecutionConfig.get_wallet_address(),
            "wrapAndUnwrapSol": True,
            "prioritizationFeeLamports": "auto",
            "dynamicComputeUnitLimit": True,
            "dynamicSlippage": True,
        }
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                text = await resp.text()
                logger.error(f"Jupiter Swap API Error: {text}")
                return None
            data = await resp.json()
            return data.get("swapTransaction")

    async def close(self):
        if self.session:
            await self.session.close()

    @staticmethod
    def deserialize_and_sign(b64_tx_str):
        try:
            tx_bytes = base64.b64decode(b64_tx_str)
            txn = VersionedTransaction.from_bytes(tx_bytes)
            signature = ExecutionConfig.get_payer_keypair().sign_message(txn.message.to_bytes())
            txn = VersionedTransaction.populate(txn.message, [signature])
            return txn
        except Exception as e:
            logger.error(f"Signing Error: {e}")
            raise
