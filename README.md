# CSE250A Final Project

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

```bash
python3 dqn/agent.py --seed <seed used during training> --eval_model "<.pth file of the model>"
```

Use no argument for default values:

```bash
python3 src/agent.py
```