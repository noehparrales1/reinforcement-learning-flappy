from flappyrl.envs.flappy_bird import FlappyBirdEnv
from experience_memory import ExperienceMemory
from config import Config
from dqn import DQN
from itertools import count
import torch
import random
import gymnasium
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import shutil
import tyro
import wandb
from tqdm import tqdm


device = "cuda" if torch.cuda.is_available() else "cpu"


class Agent:

    def __init__(self, config):

        if config.train:
            render_mode = "rgb_array"
        else:
            render_mode = "human"

        self.config = config

        self.env = gymnasium.make("FlappyBird", render_mode=render_mode, use_lidar=False)
        self.eval_env = gymnasium.make("FlappyBird-v0", render_mode="rgb_array", use_lidar=False)
        #self.env = gymnasium.make("CartPole-v1", render_mode="human")

        # Hyperparameters and other configs
        self.batch_size          = config.batch_size
        self.eps_init            = config.eps_init
        self.min_eps             = config.min_eps
        self.eps_decay           = config.eps_decay
        self.discount_factor     = config.discount_factor
        self.learning_rate       = config.lr
        self.update_target       = config.target_update
        self.memory_size         = config.memory_size
        self.num_steps           = config.max_steps
        self.checkpoint_interval = config.checkpoint_interval
        self.exp_dir             = config.exp_dir
        self.seed                = config.seed
        self.training            = config.train
        self.eval_model          = config.eval_model
        self.eval_interval       = config.eval_interval
        self.num_eval_episodes   = config.num_eval_episodes
        self.max_eval_steps      = config.max_eval_steps

        self.wandb_project: str = "flappyrl"
        """wandb project to use"""
        self.wandb_entity: str = "vanshraisaini-uc-san-diego"
        """wandb entity to use"""

        # TensorBoard writer
        self.writer = SummaryWriter()

    def run(self):

        np.random.seed(self.seed)
        random.seed(self.seed)

        # reset env
        env = self.env
        obs, _ = env.reset()

        eval_env = self.eval_env
        eval_obs, _ = eval_env.reset()

        # clear out old directory
        if self.training:
            if os.path.exists(os.path.join(self.exp_dir, f"{self.seed}")):
                shutil.rmtree(os.path.join(self.exp_dir, f"{self.seed}"), ignore_errors=True)
            os.makedirs(os.path.join(self.exp_dir, f"{self.seed}"), exist_ok=True)
            writer = SummaryWriter(log_dir=os.path.join(self.exp_dir, f"{self.seed}"))
            print("Saving training data to", os.path.join(self.exp_dir, f"{self.seed}"))

            wandb.init(project=self.wandb_project, entity=self.wandb_entity, name=f"DQN_Agent_{self.seed}")
            wandb.config.update(self.config)

        def log_metrics(step: int, metrics):
            wandb.log({**metrics, "step": step})
            for k, v in metrics.items():
                writer.add_scalar(k, v, step)

        # Creating nerual network for Q function approximation
        observation_dimension = env.observation_space.shape[0]
        action_dimension = env.action_space.n

        policy             = DQN(input_dim=observation_dimension, output_dim=action_dimension).to(device)
        self.loss_function = torch.nn.MSELoss()
        self.optimizer     = torch.optim.Adam(params=policy.parameters(), lr=self.learning_rate)

        epsilon = self.eps_init

        if self.training:
            memory_buffer = ExperienceMemory(capacity=100000, seed=self.seed)
            target_policy = DQN(input_dim=observation_dimension, output_dim=action_dimension).to(device)
            target_policy.load_state_dict(policy.state_dict())
        else:
            policy.load_state_dict(torch.load(os.path.join(self.exp_dir, str(self.seed), self.eval_model), map_location=device))
            policy.eval()

        steps = 0

        pbar = tqdm(range(self.num_steps))

        eps_return = 0
        eps_count = 0
        eps_len = 0

        for step in pbar:
            eps_len += 1
            steps   += 1
            epsilon = max(self.min_eps, epsilon*self.eps_decay)

            if(self.training and random.random() < epsilon):
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    action = policy(state_tensor).argmax().item()

            next_obs, reward, terminal, truncated, info = env.step(action)
            eps_return += reward

            if self.training:
                # Storing experience in memory
                memory_buffer.push(obs, action, reward, next_obs, terminal)
                if len(memory_buffer) >= self.batch_size:
                    batch = memory_buffer.sample(self.batch_size)
                    loss = self.optimize_policy(batch, policy, target_policy)
                if steps > self.update_target:
                    target_policy.load_state_dict(policy.state_dict())
                    steps = 0

            obs = next_obs

            pbar.set_description(f"Episode {eps_count}, Return: {eps_return:.2f}")
            pbar.update(1)

            if step % self.eval_interval == 0:
                eval_metrics = {
                    "eval/return": 0,
                    "eval/length": 0,
                    "eval/score": 0
                }
                for _ in range(self.num_eval_episodes):
                    eval_obs, _ = eval_env.reset()
                    done = False
                    eval_return = 0
                    eval_len = 0
                    while not done and eval_len < self.max_eval_steps:
                        with torch.no_grad():
                            eval_state_tensor = torch.tensor(eval_obs, dtype=torch.float32, device=device).unsqueeze(0)
                            action = policy(eval_state_tensor).argmax().item()
                        eval_obs, eval_reward, eval_terminal, eval_truncated, eval_info = eval_env.step(action)
                        done = eval_terminal or eval_truncated
                        eval_return += eval_reward
                        eval_len += 1
                    eval_metrics["eval/return"] += eval_return
                    eval_metrics["eval/length"] += eval_len
                    eval_metrics["eval/score"] += eval_info["score"]
                eval_metrics["eval/return"] /= self.num_eval_episodes
                eval_metrics["eval/length"] /= self.num_eval_episodes
                eval_metrics["eval/score"] /= self.num_eval_episodes
                log_metrics(step, eval_metrics)


            if self.training:
                if self.checkpoint_interval > 0 and step % self.checkpoint_interval == 0 and step > 0:
                    self.save_checkpoint(step, policy)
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
        self.save_checkpoint(step + 1, policy) # save final checkpoint


    def save_checkpoint(self, step: int, policy):
        if not self.training:
            return
        save_path = os.path.join(self.exp_dir, f"{self.seed}", f"model_step_{step}.pth")
        torch.save(policy.state_dict(), save_path)

        artifact = wandb.Artifact("model", type="checkpoint")
        artifact.add_file(save_path)
        wandb.log_artifact(artifact)

    def optimize_policy(self, batch, policy, target_policy):

        states      = []
        actions     = []
        rewards     = []
        next_states = []
        dones       = []

        # ----- convert batch into tensors -----
        for s, a, r, ns, d in batch:
            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(ns)
            dones.append(d)

        states      = torch.tensor(states, dtype=torch.float32, device=device)
        actions     = torch.tensor(actions, dtype=torch.int64, device=device)
        rewards     = torch.tensor(rewards, dtype=torch.float32, device=device)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=device)
        dones       = torch.tensor(dones, dtype=torch.float32, device=device)

        q_values = policy(states)                     # shape: [batch, num_actions]
        q_s_a   = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # ----- Q-target -----
        next_q = target_policy(next_states).max(dim=1)[0]
        target = rewards + (1 - dones) * self.discount_factor * next_q

        # ----- Loss -----
        loss = self.loss_function(q_s_a, target.detach())  # detach target!

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    agent = Agent(cfg)
    agent.run()

# To visualize in TensorBoard, run:
# tensorboard --logdir=runs
