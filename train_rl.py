# train_rl.py
from stable_baselines3 import DDPG
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class MusicEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=0, high=1, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0, high=1, shape=(5,), dtype=np.float32)
    def reset(self, seed=None, options=None):
        self.state = np.random.rand(5)
        return self.state, {}
    def step(self, action):
        reward = np.mean(action)
        next_state = np.random.rand(5)
        return next_state, reward, False, False, {}

env = MusicEnv()
model = DDPG("MlpPolicy", env, verbose=0)
model.learn(total_timesteps=5000)
model.save("ddpg_model")
print("RL model trained and saved as ddpg_model.zip")