from dataclasses import dataclass
import tyro
import numpy as np
import os
import gymnasium as gym
import flappyrl.envs
@dataclass
class Evaluate:
    exp_dir: str = "runs/tabular_q"
    """directory to load checkpoints and logs"""
    step: int = 1_999_999
    """step to load q table from"""

    seed: int = 42
    """seed to use for evaluation"""

    num_episodes: int = 10

    render_mode: str = "human"

def evaluate(cfg: Evaluate):
    env = gym.make("FlappyBird-v0", render_mode=cfg.render_mode, use_lidar=False)
    env.reset()
    # load q table
    q_table = np.load(os.path.join(cfg.exp_dir, f"{cfg.seed}", f"q_table_{cfg.step}.npy"))
    bin_count = q_table.shape[0]
    def process_obs(obs: np.ndarray, bin_count: int) -> np.ndarray:
        # TODO make this function shared?
        # maps continuous observation data to discrete indexes that map to table entries
        obs = obs + 1.0 -1e-8 # shift to range [0, 2 - 1e-16]. -1e-8 so we don't bin values just for 2
        obs = obs * bin_count / 2
        obs = np.floor(obs).astype(int)
        return obs
    for episode in range(cfg.num_episodes):
        obs, _ = env.reset()
        done = False
        eps_return = 0
        eps_len = 0
        while not done:
            action = np.argmax(q_table[tuple(process_obs(obs, bin_count=bin_count))])
            obs, reward, terminal, truncated, info = env.step(action)
            env.render()
            print(f"Episode {episode}, Return: {eps_return:.2f}")
            done = terminal or truncated
            eps_return += reward
            eps_len += 1
            if terminal or truncated:
                eps_return = 0
                eps_len = 0
                print(f"Episode {episode}, Return: {eps_return:.2f}")
                break
if __name__ == "__main__":
    cfg = tyro.cli(Evaluate)
    evaluate(cfg=cfg)