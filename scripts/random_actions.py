import gymnasium as gym
import flappyrl.envs
import numpy as np
if __name__ == "__main__":
    env = gym.make("FlappyBird-v0", render_mode="human", use_lidar=False)
    env.reset()
    while True:
        action = 0
        if np.random.random() < 0.05:
            action = 1
        obs, reward, terminal, truncated, info = env.step(action)
        if terminal:
            print(f"Env terminated with score {info['score']}")
            env.reset()
        if truncated:
            print(f"Env truncated after max episode steps with score {info['score']}")
            env.reset()
        env.render()