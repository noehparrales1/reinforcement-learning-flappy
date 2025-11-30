from dataclasses import dataclass
import random
from tqdm import tqdm
import gymnasium as gym
import flappyrl.envs
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import os
import tyro
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


@dataclass
class SweepConfig:
    num_configs: int = 5
    steps_per_config: int = 1_000_000
    exp_dir: str = "runs/hyperparam_sweep"
    seed: int = 42


def sample_hyperparameters(config_id: int, seed: int):
    rng = np.random.RandomState(seed + config_id)
    
    lr = np.exp(rng.uniform(np.log(0.01), np.log(0.5)))
    gamma = rng.uniform(0.9, 0.999)
    epsilon = rng.uniform(0.3, 0.9)
    bin_count = rng.choice([3, 4])
    
    return {
        'lr': float(lr),
        'gamma': float(gamma),
        'epsilon': float(epsilon),
        'bin_count': int(bin_count),
        'seed': seed + config_id,
    }


def train_config(hyperparams, exp_dir, config_id, num_steps):
    np.random.seed(hyperparams['seed'])
    random.seed(hyperparams['seed'])
    
    env = gym.make("FlappyBird-v0", render_mode="rgb_array", use_lidar=False)
    obs, _ = env.reset()
    
    config_dir = os.path.join(exp_dir, f"config_{config_id}")
    os.makedirs(config_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=config_dir)
    
    with open(os.path.join(config_dir, "hyperparams.json"), 'w') as f:
        json.dump(hyperparams, f, indent=2)
    
    q_table = np.zeros([hyperparams['bin_count']] * 12 + [2])
    
    def process_obs(obs):
        obs = obs + 1.0 - 1e-8
        obs = obs * hyperparams['bin_count'] / 2
        obs = np.floor(obs).astype(int)
        return obs
    
    episode_scores = []
    episode_returns = []
    eps_return = 0
    eps_count = 0
    eps_len = 0
    
    pbar = tqdm(range(num_steps), desc=f"Config {config_id}")
    
    for step in pbar:
        eps_len += 1
        discrete_obs = tuple(process_obs(obs))
        
        epsilon = max(0.01, hyperparams['epsilon'] * (1 - step / num_steps))
        
        if np.random.random() > epsilon:
            action = int(np.argmax(q_table[discrete_obs]))
        else:
            action = 1 if np.random.random() > 0.9 else 0
        
        next_obs, reward, terminal, truncated, info = env.step(action)
        eps_return += reward
        
        next_discrete_obs = tuple(process_obs(next_obs))
        q_table[discrete_obs][action] = (1 - hyperparams['lr']) * q_table[discrete_obs][action] + \
                                         hyperparams['lr'] * (reward + hyperparams['gamma'] * np.max(q_table[next_discrete_obs]))
        
        obs = next_obs
        
        if terminal or truncated:
            writer.add_scalar("train/score", info["score"], eps_count)
            writer.add_scalar("train/return", eps_return, eps_count)
            episode_scores.append(info["score"])
            episode_returns.append(eps_return)
            
            recent_avg = np.mean(episode_scores[-100:]) if len(episode_scores) >= 100 else np.mean(episode_scores)
            pbar.set_description(f"Config {config_id} | Ep {eps_count} | Avg Score: {recent_avg:.1f}")
            
            eps_return = 0
            eps_len = 0
            eps_count += 1
            obs, _ = env.reset()
    
    writer.close()
    env.close()
    
    final_window = episode_scores[-len(episode_scores)//10:]
    final_returns = episode_returns[-len(episode_returns)//10:]
    return {
        'avg_score': float(np.mean(final_window)),
        'avg_return': float(np.mean(final_returns)),
        'max_score': float(np.max(episode_scores)),
        'max_return': float(np.max(episode_returns)),
        'total_episodes': eps_count
    }


def run_sweep(cfg: SweepConfig):
    os.makedirs(cfg.exp_dir, exist_ok=True)
    
    print(f"Running hyperparameter sweep with {cfg.num_configs} configurations\n")
    
    results = []
    
    for config_id in range(cfg.num_configs):
        print(f"\n{'='*50}")
        print(f"Configuration {config_id + 1}/{cfg.num_configs}")
        print(f"{'='*50}")
        
        hyperparams = sample_hyperparameters(config_id, cfg.seed)
        print(f"Learning Rate: {hyperparams['lr']:.4f}")
        print(f"Gamma: {hyperparams['gamma']:.4f}")
        print(f"Epsilon: {hyperparams['epsilon']:.4f}")
        print(f"Bin Count: {hyperparams['bin_count']}")
        
        metrics = train_config(hyperparams, cfg.exp_dir, config_id, cfg.steps_per_config)
        
        print(f"\nResults:")
        print(f"  Average Score: {metrics['avg_score']:.2f}")
        print(f"  Average Return: {metrics['avg_return']:.2f}")
        print(f"  Max Score: {metrics['max_score']:.2f}")
        
        results.append({
            'config_id': config_id,
            **hyperparams,
            **metrics
        })
    
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(cfg.exp_dir, "results.csv"), index=False)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].scatter(df['lr'], df['avg_score'], s=100, alpha=0.6, c='blue')
    axes[0, 0].set_xlabel('Learning Rate')
    axes[0, 0].set_ylabel('Average Score')
    axes[0, 0].set_xscale('log')
    axes[0, 0].set_title('Learning Rate vs Score')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].scatter(df['gamma'], df['avg_score'], s=100, alpha=0.6, c='orange')
    axes[0, 1].set_xlabel('Gamma (Discount Factor)')
    axes[0, 1].set_ylabel('Average Score')
    axes[0, 1].set_title('Gamma vs Score')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].scatter(df['epsilon'], df['avg_score'], s=100, alpha=0.6, c='green')
    axes[1, 0].set_xlabel('Initial Epsilon')
    axes[1, 0].set_ylabel('Average Score')
    axes[1, 0].set_title('Epsilon vs Score')
    axes[1, 0].grid(True, alpha=0.3)
    
    if df['bin_count'].nunique() > 1:
        df.boxplot(column='avg_score', by='bin_count', ax=axes[1, 1])
        axes[1, 1].set_xlabel('Bin Count')
        axes[1, 1].set_ylabel('Average Score')
        axes[1, 1].set_title('Bin Count vs Score')
        plt.sca(axes[1, 1])
        plt.xticks(rotation=0)
    else:
        axes[1, 1].scatter(df['lr'], df['avg_return'], s=100, alpha=0.6, c='red')
        axes[1, 1].set_xlabel('Learning Rate')
        axes[1, 1].set_ylabel('Average Return')
        axes[1, 1].set_xscale('log')
        axes[1, 1].set_title('Learning Rate vs Return')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(cfg.exp_dir, "hyperparameter_score.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].scatter(df['lr'], df['avg_return'], s=100, alpha=0.6, c='blue')
    axes[0, 0].set_xlabel('Learning Rate')
    axes[0, 0].set_ylabel('Average Return')
    axes[0, 0].set_xscale('log')
    axes[0, 0].set_title('Learning Rate vs Return')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].scatter(df['gamma'], df['avg_return'], s=100, alpha=0.6, c='orange')
    axes[0, 1].set_xlabel('Gamma (Discount Factor)')
    axes[0, 1].set_ylabel('Average Return')
    axes[0, 1].set_title('Gamma vs Return')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].scatter(df['epsilon'], df['avg_return'], s=100, alpha=0.6, c='green')
    axes[1, 0].set_xlabel('Initial Epsilon')
    axes[1, 0].set_ylabel('Average Return')
    axes[1, 0].set_title('Epsilon vs Return')
    axes[1, 0].grid(True, alpha=0.3)
    
    if df['bin_count'].nunique() > 1:
        df.boxplot(column='avg_return', by='bin_count', ax=axes[1, 1])
        axes[1, 1].set_xlabel('Bin Count')
        axes[1, 1].set_ylabel('Average Return')
        axes[1, 1].set_title('Bin Count vs Return')
        plt.sca(axes[1, 1])
        plt.xticks(rotation=0)
    else:
        axes[1, 1].scatter(df['avg_score'], df['avg_return'], s=100, alpha=0.6, c='purple')
        axes[1, 1].set_xlabel('Average Score')
        axes[1, 1].set_ylabel('Average Return')
        axes[1, 1].set_title('Score vs Return Correlation')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path_return = os.path.join(cfg.exp_dir, "hyperparameter_return.png")
    plt.savefig(plot_path_return, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nPlots saved to:")
    print(f"  - {plot_path}")
    print(f"  - {plot_path_return}")
    
    print(f"\n\n{'='*50}")
    print("FINAL COMPARISON")
    print(f"{'='*50}\n")
    
    df_sorted = df.sort_values('avg_score', ascending=False)
    
    print("Rankings (by average score):")
    for idx, row in df_sorted.iterrows():
        print(f"Config {int(row['config_id'])}: Score={row['avg_score']:.2f} | Return={row['avg_return']:.2f} | LR={row['lr']:.4f} | Gamma={row['gamma']:.4f} | Epsilon={row['epsilon']:.4f} | Bins={int(row['bin_count'])}")
    
    print(f"\nBest Configuration: Config {int(df_sorted.iloc[0]['config_id'])}")
    print(f"  Learning Rate: {df_sorted.iloc[0]['lr']:.4f}")
    print(f"  Gamma: {df_sorted.iloc[0]['gamma']:.4f}")
    print(f"  Epsilon: {df_sorted.iloc[0]['epsilon']:.4f}")
    print(f"  Bin Count: {int(df_sorted.iloc[0]['bin_count'])}")
    print(f"  Average Score: {df_sorted.iloc[0]['avg_score']:.2f}")
    print(f"  Average Return: {df_sorted.iloc[0]['avg_return']:.2f}")
    
    print(f"\nResults saved to: {cfg.exp_dir}/results.csv")
    print(f"TensorBoard logs: tensorboard --logdir {cfg.exp_dir}")


if __name__ == "__main__":
    cfg = tyro.cli(SweepConfig)
    run_sweep(cfg=cfg)