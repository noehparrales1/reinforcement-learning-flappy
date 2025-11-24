@dataclass
class Evaluate:
    exp_dir: str = "runs/tabular_q"
    """directory to load checkpoints and logs"""

    seed: int = 42
    """seed to use for evaluation"""

    def evaluate(self):
        pass