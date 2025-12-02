from dataclasses import dataclass
import random
from tqdm import tqdm
import gymnasium as gym
import flappyrl.envs
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import os
import shutil
import tyro
import wandb
@dataclass
class TabularQ:
    epsilon: float = 0.5
    epsilon_schedule_min: float = 0.01
    epsilon_schedule_steps: int = 400_000
    discount: float = 0.99
    num_steps: int = 1_000_000
    seed: int = 42
    bin_count: int = 5
    # with default obs dims (12) and bin count 5, Q table takes up 4gb of disk space. Don't save too many!
    lr: float = 1e-1
    checkpoint_interval: int = -1
    eval_interval: int = 50_000
    num_eval_episodes: int = 10

    algo_label: str = "Tabular"

    exp_dir: str = "runs/tabular_q"
    """directory to save checkpoints and logs"""
    wandb_project: str = "flappyrl"
    """wandb project to use"""
    wandb_entity: str = "vanshraisaini-uc-san-diego"
    """wandb entity to use"""
def epsilon_schedule(init_epsilon, step: int, total: int, min_epsilon: float = 0.01):
    # set total to when we want agent to start to be greedy
    return max(min_epsilon, init_epsilon - (init_epsilon) * (step / total))

def train(cfg: TabularQ):
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    # create env
    env = gym.make("FlappyBird-v0", render_mode="rgb_array", use_lidar=False)
    eval_env = gym.make("FlappyBird-v0", render_mode="rgb_array", use_lidar=False)
    eval_obs, _ = eval_env.reset()
    obs, _ = env.reset()

    # clear out old directory
    if os.path.exists(os.path.join(cfg.exp_dir, f"{cfg.seed}")):
        shutil.rmtree(os.path.join(cfg.exp_dir, f"{cfg.seed}"), ignore_errors=True)
    os.makedirs(os.path.join(cfg.exp_dir, f"{cfg.seed}"), exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(cfg.exp_dir, f"{cfg.seed}"))
    wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity, name=f"tabular_q_{cfg.seed}")
    wandb.config.update(cfg)
    def log_metrics(step: int, metrics):
        wandb.log({**metrics, "step": step})
        for k, v in metrics.items():
            writer.add_scalar(k, v, step)
    print("Saving training data to", os.path.join(cfg.exp_dir, f"{cfg.seed}"))
    
    def save_checkpoint(step: int):
        np.save(os.path.join(cfg.exp_dir, f"{cfg.seed}", f"q_table_{step}.npy"), q_table)
        wandb.save(os.path.join(cfg.exp_dir, f"{cfg.seed}", f"q_table_{step}.npy"))
    # create q table for discretized observation space version
    # obs ranges from -1 to 1 for each dimension
    # full table just to hold the obs data would be [bin_count] * obs_dim
    # this uses a ton of memory if obs dims is too high (bin_count^obs_dim * action_space.n entries!)
    q_table = np.zeros([cfg.bin_count] * env.observation_space.shape[0] + [env.action_space.n])

    def process_obs(obs: np.ndarray, bin_count: int) -> np.ndarray:
        # maps continuous observation data to discrete indexes that map to table entries
        obs = obs + 1.0 -1e-8 # shift to range [0, 2 - 1e-16]. -1e-8 so we don't bin values just for 2
        obs = obs * bin_count / 2
        obs = np.floor(obs).astype(int)
        return obs

    pbar = tqdm(range(cfg.num_steps))
    eps_return = 0
    eps_count = 0
    eps_len = 0
    for step in pbar:
        eps_len += 1
        discrete_obs = tuple(process_obs(obs, cfg.bin_count))
        epsilon = epsilon_schedule(cfg.epsilon, step, cfg.epsilon_schedule_steps, cfg.epsilon_schedule_min)
        if np.random.random() > epsilon:
            # take policy action if p > epsilon
            action = int(np.argmax(q_table[discrete_obs]))
        else:
            # take random action if p <= epsilon
            if np.random.random() < 0.9:
                action = 0
            else:
                action = 1
            # bias actions towards not jumping given how much time lasts between needing to jump
        next_obs, reward, terminal, truncated, info = env.step(action)
        eps_return += reward

        # update q table
        # polyak update
        new_q = (1 - cfg.lr) * q_table[discrete_obs][action] + cfg.lr * (reward + cfg.discount * np.max(q_table[tuple(process_obs(next_obs, cfg.bin_count))]))
        q_table[discrete_obs][action] = new_q


        obs = next_obs


        pbar.set_description(f"Episode {eps_count}, Return: {eps_return:.2f}")
        pbar.update(1)
        if cfg.checkpoint_interval > 0 and step % cfg.checkpoint_interval == 0 and step > 0:
            save_checkpoint(step)
        if step % cfg.eval_interval == 0:
            eval_metrics = {
                "eval/return": 0,
                "eval/length": 0,
                "eval/score": 0,
            }
            for _ in range(cfg.num_eval_episodes):
                eval_obs, _ = eval_env.reset()
                done = False
                eval_return = 0
                eval_len = 0
                while not done:
                    action = np.argmax(q_table[tuple(process_obs(eval_obs, cfg.bin_count))])
                    eval_obs, reward, terminal, truncated, info = eval_env.step(action)
                    done = terminal or truncated
                    eval_return += reward
                    eval_len += 1
                eval_metrics["eval/return"] += eval_return
                eval_metrics["eval/length"] += eval_len
                eval_metrics["eval/score"] += info["score"]
            eval_metrics["eval/return"] /= cfg.num_eval_episodes
            eval_metrics["eval/length"] /= cfg.num_eval_episodes
            eval_metrics["eval/score"] /= cfg.num_eval_episodes
            log_metrics(step, eval_metrics)

        if terminal or truncated:
            log_metrics(step, {
                "train/return": eps_return,
                "train/epsilon": epsilon,
                "train/length": eps_len,
                "train/score": info["score"],
            })
            eps_return = 0
            eps_len = 0
            eps_count += 1
            obs, _ = env.reset()
    save_checkpoint(step + 1) # save final checkpoint

if __name__ == "__main__":
    cfg = tyro.cli(TabularQ)
    train(cfg=cfg)