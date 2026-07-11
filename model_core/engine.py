import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm
import json

from .config import ModelConfig
from .data_loader import CryptoDataLoader
from .alphagpt import AlphaGPT, NewtonSchulzLowRankDecay, StableRankMonitor
from .vm import StackVM
from .backtest import MemeBacktest

class AlphaEngine:
    def __init__(self, use_lord_regularization=True, lord_decay_rate=1e-3, lord_num_iterations=5,
                 use_actor_critic=True, critic_loss_weight=0.5):
        """
        Initialize AlphaGPT training engine with Actor-Critic support.

        Args:
            use_lord_regularization: Enable Low-Rank Decay (LoRD) regularization
            lord_decay_rate: Strength of LoRD regularization
            lord_num_iterations: Number of Newton-Schulz iterations per step
            use_actor_critic: Enable Actor-Critic training (uses critic head as baseline)
            critic_loss_weight: Weight of critic loss in total loss (default: 0.5)
        """
        self.loader = CryptoDataLoader()
        self.loader.load_data()

        self.model = AlphaGPT().to(ModelConfig.DEVICE)

        # Standard optimizer
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        # Low-Rank Decay regularizer
        self.use_lord = use_lord_regularization
        if self.use_lord:
            self.lord_opt = NewtonSchulzLowRankDecay(
                self.model.named_parameters(),
                decay_rate=lord_decay_rate,
                num_iterations=lord_num_iterations,
                target_keywords=["q_proj", "k_proj", "attention", "qk_norm"]
            )
            self.rank_monitor = StableRankMonitor(
                self.model,
                target_keywords=["q_proj", "k_proj"]
            )
        else:
            self.lord_opt = None
            self.rank_monitor = None

        self.vm = StackVM()
        self.bt = MemeBacktest()

        # Actor-Critic config
        self.use_actor_critic = use_actor_critic
        self.critic_loss_weight = critic_loss_weight

        self.best_score = -float('inf')
        self.best_formula = None
        self.training_history = {
            'step': [],
            'avg_reward': [],
            'best_score': [],
            'stable_rank': [],
            'critic_loss': [],
        }

    def train(self):
        mode_str = "Actor-Critic" if self.use_actor_critic else "REINFORCE"
        lord_str = "+ LoRD" if self.use_lord else ""
        print(f"🚀 Starting Meme Alpha Mining ({mode_str} {lord_str})...")
        if self.use_lord:
            print(f"   LoRD Regularization enabled")
            print(f"   Target keywords: ['q_proj', 'k_proj', 'attention', 'qk_norm']")
        if self.use_actor_critic:
            print(f"   Actor-Critic: critic_loss_weight={self.critic_loss_weight}")

        pbar = tqdm(range(ModelConfig.TRAIN_STEPS))

        for step in pbar:
            bs = ModelConfig.BATCH_SIZE
            inp = torch.zeros((bs, 1), dtype=torch.long, device=ModelConfig.DEVICE)

            log_probs = []
            tokens_list = []
            last_value = None

            for _ in range(ModelConfig.MAX_FORMULA_LEN):
                logits, value, _ = self.model(inp)
                dist = Categorical(logits=logits)
                action = dist.sample()

                log_probs.append(dist.log_prob(action))
                tokens_list.append(action)
                inp = torch.cat([inp, action.unsqueeze(1)], dim=1)
                last_value = value.squeeze(-1)  # [batch_size]

            seqs = torch.stack(tokens_list, dim=1)

            rewards = torch.zeros(bs, device=ModelConfig.DEVICE)

            for i in range(bs):
                formula = seqs[i].tolist()

                res = self.vm.execute(formula, self.loader.feat_tensor)

                if res is None:
                    rewards[i] = -5.0
                    continue

                if res.std() < 1e-4:
                    rewards[i] = -2.0
                    continue

                score, ret_val = self.bt.evaluate(res, self.loader.raw_data_cache, self.loader.target_ret)
                rewards[i] = score

                if score.item() > self.best_score:
                    self.best_score = score.item()
                    self.best_formula = formula
                    tqdm.write(f"[!] New King: Score {score:.2f} | Ret {ret_val:.2%} | Formula {formula}")

            # Compute advantage and losses
            if self.use_actor_critic and last_value is not None:
                # Actor-Critic: use critic value as baseline
                with torch.no_grad():
                    adv = rewards - last_value
                # Policy loss
                policy_loss = 0
                for t in range(len(log_probs)):
                    policy_loss += -log_probs[t] * adv
                policy_loss = policy_loss.mean()

                # Critic loss: MSE between predicted value and actual reward
                critic_loss = F.mse_loss(last_value, rewards)

                # Total loss
                loss = policy_loss + self.critic_loss_weight * critic_loss
                critic_loss_val = critic_loss.item()
            else:
                # Vanilla REINFORCE: normalize rewards as advantage
                adv = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

                loss = 0
                for t in range(len(log_probs)):
                    loss += -log_probs[t] * adv
                loss = loss.mean()
                critic_loss_val = 0.0

            # Gradient step
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

            # Apply Low-Rank Decay regularization
            if self.use_lord:
                self.lord_opt.step()

            # Logging
            avg_reward = rewards.mean().item()
            postfix_dict = {'AvgRew': f"{avg_reward:.3f}", 'BestScore': f"{self.best_score:.3f}"}
            if self.use_actor_critic:
                postfix_dict['CLoss'] = f"{critic_loss_val:.3f}"

            if self.use_lord and step % 100 == 0:
                stable_rank = self.rank_monitor.compute()
                postfix_dict['Rank'] = f"{stable_rank:.2f}"
                self.training_history['stable_rank'].append(stable_rank)

            self.training_history['step'].append(step)
            self.training_history['avg_reward'].append(avg_reward)
            self.training_history['best_score'].append(self.best_score)
            self.training_history['critic_loss'].append(critic_loss_val)

            pbar.set_postfix(postfix_dict)

        # Save best formula with version info
        strategy_data = {
            'version': 2,
            'vocab_size': self.model.vocab_size,
            'feature_count': self.model.features_list.__len__(),
            'formula': self.best_formula,
        }
        with open("best_meme_strategy.json", "w") as f:
            json.dump(strategy_data, f, indent=2)

        # Save training history
        import json as js
        with open("training_history.json", "w") as f:
            js.dump(self.training_history, f)

        print(f"\n✓ Training completed!")
        print(f"  Best score: {self.best_score:.4f}")
        print(f"  Best formula: {self.best_formula}")


if __name__ == "__main__":
    eng = AlphaEngine(use_lord_regularization=True, use_actor_critic=True)
    eng.train()