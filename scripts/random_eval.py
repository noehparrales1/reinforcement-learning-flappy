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

def evaluate(cfg: Args):
    policy = lambda obs: 1 if np.random.random() < 0.1 else 0
    evaluate_policy(cfg.eval, policy=policy)
    
if __name__ == "__main__":
    cfg = tyro.cli(Args)
    evaluate(cfg=cfg)