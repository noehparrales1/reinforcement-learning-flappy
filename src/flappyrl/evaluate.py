# code to evaluate a policy
from dataclasses import dataclass
from typing import Callable
import gymnasium as gym
import numpy as np
import os
import flappyrl.envs
from tqdm import tqdm
@dataclass
class Evaluate:
    

    seed: int = 42
    """seed to use for evaluation"""

    num_episodes: int = 100

    render_mode: str = "human"
    """Can be "human", "rgb_array", or None. TODO: if rgb_array this should save videos to videos/ folder"""

    verbose: bool = True

def evaluate_policy(cfg: Evaluate, policy: Callable):
    env = gym.make("FlappyBird-v0", render_mode=cfg.render_mode, use_lidar=False)
    env.reset(seed=cfg.seed)
    # load q table
    

    episode_scores = []
    episode_returns = []
    episode_lengths = []
    pbar = tqdm(range(cfg.num_episodes))
    for episode in pbar:
        obs, _ = env.reset()
        done = False
        eps_return = 0
        eps_len = 0
        while not done:
            action = policy(obs)
            obs, reward, terminal, truncated, info = env.step(action)
            if cfg.render_mode != "none":
                env.render()
            done = terminal or truncated
            eps_return += reward
            eps_len += 1
            pbar.set_description(f"Episode {episode}, Return: {eps_return:.2f}")
            if terminal or truncated:
                episode_scores.append(info["score"])
                episode_returns.append(eps_return)
                episode_lengths.append(eps_len)
                eps_return = 0
                eps_len = 0
                break
    out = dict(
        score=np.mean(episode_scores),
        eps_return=np.mean(episode_returns),
        eps_length=np.mean(episode_lengths),
    )
    if cfg.verbose:
        print(f"Average score (num of pipes passed): {out['score']:.2f}")
        print(f"Average return: {out['eps_return']:.2f}")
        print(f"Average length: {out['eps_length']:.2f}")
    return out