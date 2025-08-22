import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

def generate_synthetic_stock_data(days=1000, initial_price=100, volatility=0.02):
    """
    Generates a synthetic stock price history DataFrame.
    """
    dates = pd.to_datetime(pd.date_range(start='2020-01-01', periods=days, freq='D'))
    prices = np.zeros(days)
    prices[0] = initial_price

    for i in range(1, days):
        daily_return = np.random.normal(0, volatility)
        prices[i] = prices[i-1] * (1 + daily_return)

    df = pd.DataFrame({'Close': prices}, index=dates)
    return df

class TradingEnv(gym.Env):
    """
    A stock trading environment for reinforcement learning.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, df, lookback_window_size=50, initial_balance=10000):
        super(TradingEnv, self).__init__()

        self.df = df.dropna()
        self.lookback_window_size = lookback_window_size
        self.initial_balance = initial_balance

        self.action_space = spaces.Discrete(3) # 0:Hold, 1:Buy, 2:Sell
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(self.lookback_window_size,), dtype=np.float32
        )

        self.stock_history = self.df['Close'].values
        self.max_steps = len(self.df) - 1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_balance = self.initial_balance
        self.shares_held = 0
        self.current_step = self.lookback_window_size

        state = self._get_state()
        info = self._get_info()

        return state, info

    def _get_state(self):
        if self.current_step < self.lookback_window_size:
             return np.zeros(self.lookback_window_size, dtype=np.float32)
        state = self.stock_history[self.current_step - self.lookback_window_size : self.current_step]
        return state.astype(np.float32)

    def _get_info(self):
        return {
            'total_portfolio_value': self.current_balance + self.shares_held * self._current_price(),
            'shares_held': self.shares_held,
            'current_balance': self.current_balance
        }

    def _current_price(self):
        return self.stock_history[min(self.current_step, self.max_steps)]

    def step(self, action):
        portfolio_value_before = self.current_balance + self.shares_held * self.stock_history[self.current_step-1]
        current_price = self._current_price()

        if action == 1: # Buy
            if self.current_balance > current_price and current_price > 0:
                num_shares_to_buy = self.current_balance // current_price
                self.shares_held += num_shares_to_buy
                self.current_balance -= num_shares_to_buy * current_price
        elif action == 2: # Sell
            if self.shares_held > 0:
                self.current_balance += self.shares_held * current_price
                self.shares_held = 0

        self.current_step += 1

        portfolio_value_after = self.current_balance + self.shares_held * self._current_price()
        reward = portfolio_value_after - portfolio_value_before

        next_state = self._get_state()
        info = self._get_info()
        terminated = self.current_step >= self.max_steps
        truncated = False

        return next_state, reward, terminated, truncated, info

def main():
    """
    Main function to train and evaluate a PPO trading agent.
    """
    TRAIN_TIMESTEPS = 30000
    TOTAL_DAYS = 1000
    TRAIN_END_DAY = 700

    print("1. Generating synthetic stock data...")
    stock_data = generate_synthetic_stock_data(days=TOTAL_DAYS)

    # Split data for training and testing
    train_data = stock_data.iloc[:TRAIN_END_DAY]
    test_data = stock_data.iloc[TRAIN_END_DAY:]

    print("2. Setting up the training environment...")
    train_env = TradingEnv(df=train_data, lookback_window_size=50, initial_balance=10000)

    print(f"3. Training the PPO agent for {TRAIN_TIMESTEPS} timesteps...")
    model = PPO("MlpPolicy", train_env, verbose=0)
    model.learn(total_timesteps=TRAIN_TIMESTEPS)
    print("   Training complete.")

    print("\n4. Setting up the evaluation environment...")
    eval_env = TradingEnv(df=test_data, lookback_window_size=50, initial_balance=10000)

    print("5. Evaluating the trained agent on unseen test data...")
    obs, info = eval_env.reset()
    start_portfolio_value = info['total_portfolio_value']
    print(f"   Starting Evaluation Portfolio Value: ${start_portfolio_value:,.2f}")

    terminated = False
    truncated = False
    while not terminated and not truncated:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)

    end_portfolio_value = info['total_portfolio_value']
    profit = end_portfolio_value - start_portfolio_value

    print("\n--- Evaluation Finished ---")
    print(f"Ending Portfolio Value: ${end_portfolio_value:,.2f}")
    print(f"Total Profit/Loss on test data: ${profit:,.2f}")
    print("---------------------------\n")
    print("The script now trains an AI agent and evaluates it on unseen data.")
    print("This is a more realistic test of a trading strategy's potential.")

if __name__ == "__main__":
    main()
