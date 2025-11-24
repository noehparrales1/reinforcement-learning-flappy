from gymnasium.envs.registration import register

# Exporting envs:
from flappy_bird_gymnasium.envs.flappy_bird_env import FlappyBirdEnv
import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "hide"

register(
    id="FlappyBird-v0",
    entry_point="flappyrl.envs.flappy_bird:FlappyBirdEnv",
)