# CSE250A Final Project

## Project Overview

This project explores reinforcement learning techniques for training agents to play Flappy Bird. We implement and compare tabular Q-learning and deep Q-learning approaches, providing scripts for training and evaluating agents. The goal is to analyze the performance and learning dynamics of different RL algorithms in a game environment.

Members: Stone Tao, <TODO add your names>

## Setup

```bash
micromamba create -n "flappyrl"
micromamba activate flappyrl
pip install -e .
```

## Q Learning Agent Training

```bash
python3 scripts/tabular_train.py --wandb-entity <your_username>
```

Run 
```bash
tensorboard --logdir runs/
```

## Q Learning Agent Evaluation

Each training script should have a corresponding eval script. Change render mode to "human" to see the agent play live. Otherwise the script by default runs 100 episodes.


```bash
python3 scripts/random_eval.py --eval.render-mode none --eval.seed 10
```

```bash
python3 scripts/tabular_eval.py --eval.render-mode none --eval.seed 10 --ckpt-dir runs/tabular_q/42
```

## Deep Q Learning Agent Training

```bash
python3 dqn/agent.py --train
```

## Deep Q Learning Agent Evaluation

Evaluation mode will run with the pygame window by default.

```bash
python3 dqn/agent.py --seed <seed used during training> --eval_model "<.pth file of the model>"
```

Use no argument for evaluating with default values-

```bash
python3 dqn/agent.py
```