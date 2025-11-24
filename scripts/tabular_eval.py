from dataclasses import dataclass
import tyro
import numpy as np
import os
import gymnasium as gym
import flappyrl.envs
from flappyrl.evaluate import evaluate_policy, Evaluate
@dataclass
class Args:
    eval: Evaluate
    ckpt_dir: str = "runs/tabular_q/42"
    """directory to load checkpoints and logs"""
    step: int = 1_999_999
    """step to load q table from"""

def evaluate(cfg: Args):
    print("Loading checkpoint from", os.path.join(cfg.ckpt_dir, f"q_table_{cfg.step}.npy"))
    q_table = np.load(os.path.join(cfg.ckpt_dir, f"q_table_{cfg.step}.npy"))
    print("Loaded q table with shape", q_table.shape)
    bin_count = q_table.shape[0]
    def process_obs(obs: np.ndarray, bin_count: int) -> np.ndarray:
        # TODO make this function shared?
        # maps continuous observation data to discrete indexes that map to table entries
        obs = obs + 1.0 -1e-8 # shift to range [0, 2 - 1e-16]. -1e-8 so we don't bin values just for 2
        obs = obs * bin_count / 2
        obs = np.floor(obs).astype(int)
        return obs

    evaluate_policy(cfg.eval, policy=lambda obs: np.argmax(q_table[tuple(process_obs(obs, bin_count))]))
    
    
if __name__ == "__main__":
    cfg = tyro.cli(Args)
    evaluate(cfg=cfg)