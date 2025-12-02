from dataclasses import dataclass

@dataclass 
class Config:
    batch_size: int            = 64
    eps_init: float            = 1.0
    min_eps: float             = 0.05
    eps_decay: float           = 0.99998
    discount_factor: float     = 0.99
    lr: float                  = 1e-3
    target_update: int         = 1000
    memory_size: int           = 100000
    max_steps: int             = 500000
    checkpoint_interval:int    = 10000
    exp_dir: str               = "runs/DQN_Agent"
    seed: int                  = 40
    train: bool                = False
    eval_model: str            = "model_step_500000.pth"
    eval_interval: int         = 10_000
    num_eval_episodes: int     = 10
    max_eval_steps: int        = 100000
    wandb_project: str         = "flappyrl"
    wandb_entity: str          = "vanshraisaini-uc-san-diego"
    algo_label: str            = "DQN"