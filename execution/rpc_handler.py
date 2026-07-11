from solana.rpc.async_api import AsyncClient
from solana.rpc.commitment import Confirmed
from loguru import logger
from .config import ExecutionConfig

class QuickNodeClient:
    def __init__(self):
        self.client = AsyncClient(ExecutionConfig.RPC_URL, commitment=Confirmed)

    async def get_balance(self):
        try:
            resp = await self.client.get_balance(ExecutionConfig.get_payer_keypair().pubkey())
            return resp.value / 1e9
        except Exception as e:
            logger.error(f"Failed to get balance: {e}")
            return 0.0

    async def get_token_balance(self, mint_address: str):
        """查询指定代币的持仓余额（raw units）。

        Args:
            mint_address: SPL Token 的 mint 地址

        Returns:
            int: 持有的原始单位数量（需除以 10**decimals 转为 UI 金额）
        """
        from solders.pubkey import Pubkey
        from solana.rpc.types import TokenAccountOpts

        try:
            wallet_pubkey = ExecutionConfig.get_payer_keypair().pubkey()
            mint_pubkey = Pubkey.from_string(mint_address)
            token_program_id = Pubkey.from_string("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA")
            opts = TokenAccountOpts(program_id=token_program_id, mint=mint_pubkey)

            resp = await self.client.get_token_accounts_by_owner_json_parsed(
                wallet_pubkey, opts
            )

            raw_balance = 0
            if resp.value:
                for account_info in resp.value:
                    amount_str = account_info.account.data.parsed['info']['tokenAmount']['amount']
                    raw_balance += int(amount_str)

            return raw_balance
        except Exception as e:
            logger.error(f"Failed to get token balance for {mint_address}: {e}")
            return 0

    async def send_and_confirm(self, txn, max_retries=3):
        try:
            signature = await self.client.send_transaction(
                txn,
                opts=None
            )
            logger.info(f"Transaction Sent: {signature.value}")
            sig_str = str(signature.value)
            await self.client.confirm_transaction(signature.value)
            logger.success(f"Transaction Confirmed: https://solscan.io/tx/{sig_str}")
            return sig_str
        except Exception as e:
            logger.error(f"Transaction Failed: {e}")
            return None

    async def close(self):
        await self.client.close()
