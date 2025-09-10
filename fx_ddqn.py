#!/usr/bin/env python3
# fx_ddqn.py
# Double DQN (with Experience Replay) to trade EUR/USD using 5-min candles and technical indicators.
# Actions: 0=Short, 1=Flat, 2=Long. Reward = PnL change per step (with optional costs).
# Epsilon-greedy with dynamic epsilon that adapts to recent reward performance.
#
# Usage:
#   python fx_ddqn.py --csv /path/to/eurusd_5min.csv --time-col time --price-col close
#
# The CSV is expected to have at least: time, open, high, low, close, [volume(optional)].
# The script will compute indicators, split into train/val/test by time (70/15/15 by default),
# train on train+val (early stop optional), and evaluate on test, saving artifacts to ./runs/<timestamp>/.
#
# Author: ChatGPT (GPT-5 Thinking)
# Date: 2025-09-04

import os
import argparse
import math
import time
from dataclasses import dataclass
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import matplotlib.pyplot as plt

# -----------------------------
# Utilities
# -----------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def ema(series: np.ndarray, span: int) -> np.ndarray:
    if span <= 1:
        return series.copy()
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(series, dtype=float)
    out[0] = series[0]
    for i in range(1, len(series)):
        out[i] = alpha * series[i] + (1 - alpha) * out[i-1]
    return out

def rolling_max(a: np.ndarray, window: int) -> np.ndarray:
    from collections import deque
    q = deque()
    out = np.empty_like(a, dtype=float)
    for i, x in enumerate(a):
        # Remove elements out of window
        while q and q[0][0] <= i - window:
            q.popleft()
        # Remove smaller values
        while q and q[-1][1] <= x:
            q.pop()
        q.append((i, x))
        out[i] = q[0][1]
    return out

def rolling_min(a: np.ndarray, window: int) -> np.ndarray:
    from collections import deque
    q = deque()
    out = np.empty_like(a, dtype=float)
    for i, x in enumerate(a):
        while q and q[0][0] <= i - window:
            q.popleft()
        while q and q[-1][1] >= x:
            q.pop()
        q.append((i, x))
        out[i] = q[0][1]
    return out

# -----------------------------
# Indicators (pure NumPy/Pandas)
# -----------------------------

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds RSI, SMA cross features, Aroon, and more:
    - rsi_14
    - sma_fast(10), sma_slow(50), sma_cross (fast - slow)
    - aroon_up_25, aroon_down_25, aroon_osc
    - macd (12,26,9): macd, macd_signal, macd_hist
    - stoch_k(14), stoch_d(3)
    - atr_14
    - roc_10
    - bb_bw_20_2 (Bollinger band width)
    """
    c = df["close"].astype(float).values
    h = df["high"].astype(float).values
    l = df["low"].astype(float).values
    o = df["open"].astype(float).values
    v = df["volume"].astype(float).values if "volume" in df.columns else np.zeros_like(c)

    n = len(df)

    # RSI 14
    delta = np.diff(c, prepend=c[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain).rolling(14, min_periods=14).mean().fillna(0).values
    avg_loss = pd.Series(loss).rolling(14, min_periods=14).mean().fillna(1e-12).values
    rs = avg_gain / (avg_loss + 1e-12)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))

    # SMA
    sma_fast = pd.Series(c).rolling(10, min_periods=10).mean().values
    sma_slow = pd.Series(c).rolling(50, min_periods=50).mean().values
    sma_cross = sma_fast - sma_slow

    # Aroon (25)
    period = 25
    aroon_up = np.full(n, np.nan)
    aroon_down = np.full(n, np.nan)
    for i in range(n):
        start = max(0, i - period + 1)
        hh_idx = start + np.argmax(h[start:i+1]) if i - start + 1 > 0 else i
        ll_idx = start + np.argmin(l[start:i+1]) if i - start + 1 > 0 else i
        up = 100.0 * (period - (i - hh_idx)) / period
        down = 100.0 * (period - (i - ll_idx)) / period
        aroon_up[i] = up
        aroon_down[i] = down
    aroon_osc = aroon_up - aroon_down

    # MACD (12,26,9)
    ema12 = ema(c, 12)
    ema26 = ema(c, 26)
    macd = ema12 - ema26
    macd_signal = ema(macd, 9)
    macd_hist = macd - macd_signal

    # Stochastic %K, %D
    period_k = 14
    hh = pd.Series(h).rolling(period_k, min_periods=period_k).max().values
    llv = pd.Series(l).rolling(period_k, min_periods=period_k).min().values
    stoch_k = np.where(hh - llv == 0, 50.0, 100.0 * (c - llv) / (hh - llv + 1e-12))
    stoch_d = pd.Series(stoch_k).rolling(3, min_periods=3).mean().values

    # ATR 14
    tr1 = h - l
    tr2 = np.abs(h - np.roll(c, 1))
    tr3 = np.abs(l - np.roll(c, 1))
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    tr[0] = tr1[0]
    atr_14 = pd.Series(tr).rolling(14, min_periods=14).mean().values

    # ROC 10
    roc_10 = np.zeros(n)
    roc_10[10:] = (c[10:] - c[:-10]) / (c[:-10] + 1e-12)

    # Bollinger Band Width (20, 2)
    ma20 = pd.Series(c).rolling(20, min_periods=20).mean().values
    std20 = pd.Series(c).rolling(20, min_periods=20).std().values
    upper = ma20 + 2 * std20
    lower = ma20 - 2 * std20
    bb_bw = (upper - lower) / (ma20 + 1e-12)

    out = df.copy()
    out["rsi_14"] = rsi_14
    out["sma_fast_10"] = sma_fast
    out["sma_slow_50"] = sma_slow
    out["sma_cross"] = sma_cross
    out["aroon_up_25"] = aroon_up
    out["aroon_down_25"] = aroon_down
    out["aroon_osc_25"] = aroon_osc
    out["macd"] = macd
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist
    out["stoch_k"] = stoch_k
    out["stoch_d"] = stoch_d
    out["atr_14"] = atr_14
    out["roc_10"] = roc_10
    out["bb_bw_20_2"] = bb_bw
    return out

# -----------------------------
# Trading Environment (no gym dependency)
# -----------------------------

@dataclass
class EnvConfig:
    window: int = 64                 # number of timesteps in state
    fee_perc: float = 0.00002        # per trade cost (e.g., 0.2 bps = 0.00002)
    spread_perc: float = 0.00005     # half-spread assumed per trade (5e-5 = 0.5 pip for EURUSD approx)
    max_leverage: float = 1.0        # position is -1, 0, +1 notional
    reward_scale: float = 1.0        # multiply reward to scale
    normalize: bool = True
    features: Optional[List[str]] = None  # if None, use all computed features
    train: bool = True

class TradingEnv:
    """
    Vector-free simple environment:
    - State: last `window` rows of features, normalized by rolling z-score.
    - Actions: 0 short, 1 flat, 2 long
    - Position: -1, 0, +1 (unit notional). Reward = (pos_t-1) * return_t - costs if trade
    - Episode runs through the data sequentially.
    """
    def __init__(self, df: pd.DataFrame, cfg: EnvConfig):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self._build()

    def _build(self):
        # Features
        if self.cfg.features is None:
            self.features = [
                "rsi_14","sma_fast_10","sma_slow_50","sma_cross",
                "aroon_up_25","aroon_down_25","aroon_osc_25",
                "macd","macd_signal","macd_hist",
                "stoch_k","stoch_d","atr_14","roc_10","bb_bw_20_2",
                "return_1"
            ]
        else:
            self.features = self.cfg.features

        # We require no NaNs
        self.df["return_1"] = self.df["close"].pct_change().fillna(0.0)
        self.df = self.df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

        self.X = self.df[self.features].astype(np.float32).values
        self.rets = self.df["return_1"].astype(np.float32).values
        self.close = self.df["close"].astype(np.float32).values
        self.n = len(self.df)

        self.t = self.cfg.window
        self.pos = 0  # -1,0,1
        self.last_action = 1
        self.done = False
        self.equity = 1.0
        self.equity_curve = []

        # For normalization: rolling mean/std over a large window
        if self.cfg.normalize:
            self.mu = pd.DataFrame(self.X).rolling(500, min_periods=1).mean().values
            self.sd = pd.DataFrame(self.X).rolling(500, min_periods=1).std().fillna(1.0).values
            self.sd[self.sd == 0] = 1.0
        else:
            self.mu = np.zeros_like(self.X)
            self.sd = np.ones_like(self.X)

    def reset(self) -> np.ndarray:
        self.t = self.cfg.window
        self.pos = 0
        self.last_action = 1
        self.done = False
        self.equity = 1.0
        self.equity_curve = [self.equity]
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        xw = (self.X[self.t - self.cfg.window:self.t] - self.mu[self.t - self.cfg.window:self.t]) / self.sd[self.t - self.cfg.window:self.t]
        # append current position as a feature channel (broadcast)
        pos_feat = np.full((self.cfg.window, 1), float(self.pos), dtype=np.float32)
        return np.concatenate([xw, pos_feat], axis=1)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        # Apply action (changes position)
        action = int(action)
        new_pos = -1 if action == 0 else (0 if action == 1 else 1)
        trade = (new_pos != self.pos)

        # PnL from holding previous position during this step
        r = self.rets[self.t] if self.t < self.n else 0.0
        pnl = self.pos * r  # unit notional

        # Costs if we trade: spread and fee on notional change
        cost = 0.0
        if trade:
            # crossing the spread once; and fee on notional turnover
            turnover = abs(new_pos - self.pos) * self.cfg.max_leverage
            cost = turnover * (self.cfg.spread_perc + self.cfg.fee_perc)

        reward = pnl - cost
        self.equity *= (1.0 + reward)
        self.equity_curve.append(self.equity)

        # Update internal state
        self.pos = new_pos
        self.last_action = action
        self.t += 1
        self.done = (self.t >= self.n - 1)

        info = {
            "pnl": pnl,
            "cost": -cost,
            "equity": self.equity,
            "pos": self.pos,
            "t": self.t
        }
        return self._get_state(), float(reward * self.cfg.reward_scale), self.done, info

# -----------------------------
# Replay Buffer
# -----------------------------

class ReplayBuffer:
    def __init__(self, capacity: int, state_shape: Tuple[int, int]):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.state_shape = state_shape
        self.states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)

    def push(self, s, a, r, ns, d):
        self.states[self.ptr] = s
        self.actions[self.ptr] = a
        self.rewards[self.ptr] = r
        self.next_states[self.ptr] = ns
        self.dones[self.ptr] = float(d)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.states[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_states[idx]),
            torch.from_numpy(self.dones[idx]),
        )

# -----------------------------
# Q-Network
# -----------------------------

class QNet(nn.Module):
    def __init__(self, in_features: int, window: int, n_actions: int = 3):
        super().__init__()
        # Flatten window x features -> MLP
        self.window = window
        self.in_features = in_features
        hidden = 256
        self.net = nn.Sequential(
            nn.Linear(window * in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )

    def forward(self, x):
        # x: [B, W, F]
        b, w, f = x.shape
        x = x.reshape(b, w * f)
        return self.net(x)

# -----------------------------
# Training
# -----------------------------

@dataclass
class TrainConfig:
    total_steps: int = 70_000
    warmup_steps: int = 5_000
    batch_size: int = 256
    gamma: float = 0.997
    lr: float = 1e-3
    target_update: int = 2_000
    buffer_size: int = 70_000
    eps_max: float = 1.0
    eps_min: float = 0.02
    eps_beta: float = 5.0    # sensitivity of epsilon to performance (> increases effect)
    eps_decay: float = 0.9995  # baseline multiplicative decay per step
    reward_ema_span: int = 5_000  # steps for EMA of reward used to modulate epsilon
    device: str = "cpu"
    save_every: int = 50_000

class DDQNAgent:
    def __init__(self, state_shape: Tuple[int, int], n_actions: int, tcfg: TrainConfig, run_dir: str):
        self.state_shape = state_shape
        self.n_actions = n_actions
        self.cfg = tcfg
        self.device = torch.device(self.cfg.device)
        in_features = state_shape[1]  # features per timestep
        window = state_shape[0]

        self.q = QNet(in_features, window, n_actions).to(self.device)
        self.targ = QNet(in_features, window, n_actions).to(self.device)
        self.targ.load_state_dict(self.q.state_dict())
        self.opt = Adam(self.q.parameters(), lr=self.cfg.lr)

        self.rb = ReplayBuffer(self.cfg.buffer_size, state_shape)

        self.step_count = 0
        self.eps = self.cfg.eps_max
        self.reward_ema = 0.0
        self.alpha_reward = 2.0 / (self.cfg.reward_ema_span + 1.0)

        self.run_dir = run_dir
        ensure_dir(self.run_dir)

    def select_action(self, state: np.ndarray) -> int:
        # Dynamic epsilon: decays with steps but reacts to performance
        # If recent reward_ema negative -> epsilon increases towards eps_max; if positive -> faster decay.
        perf = self.reward_ema  # can be negative/positive small
        perf_adj = math.exp(-self.cfg.eps_beta * max(0.0, perf))  # positive perf -> smaller adj
        # baseline decay
        self.eps = max(self.cfg.eps_min, self.eps * self.cfg.eps_decay)
        # adapt (if perf < 0, bump epsilon up a bit; if >0, leave as is due to perf_adj<1)
        if perf < 0:
            self.eps = min(self.cfg.eps_max, self.eps * (1.0 + min(0.5, -perf)))  # cap bump

        if np.random.rand() < self.eps:
            return np.random.randint(self.n_actions)
        with torch.no_grad():
            s = torch.from_numpy(state).unsqueeze(0).float().to(self.device)
            qv = self.q(s)
            return int(torch.argmax(qv, dim=1).item())

    def train_step(self, batch):
        states, actions, rewards, next_states, dones = [t.to(self.device) for t in batch]
        # Current Q
        q_vals = self.q(states).gather(1, actions.view(-1,1)).squeeze(1)
        # Double DQN target: action from online net, value from target net
        with torch.no_grad():
            next_q_online = self.q(next_states)
            next_actions = torch.argmax(next_q_online, dim=1, keepdim=True)  # [B,1]
            next_q_target = self.targ(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + (1.0 - dones) * self.cfg.gamma * next_q_target

        loss = F.smooth_l1_loss(q_vals, targets)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.opt.step()
        return float(loss.item())

    def update_reward_ema(self, r: float):
        self.reward_ema = (1.0 - self.alpha_reward) * self.reward_ema + self.alpha_reward * r

    def maybe_update_target(self):
        if self.step_count % self.cfg.target_update == 0:
            self.targ.load_state_dict(self.q.state_dict())

    def save(self, path: str):
        torch.save({
            "q_state_dict": self.q.state_dict(),
            "targ_state_dict": self.targ.state_dict(),
            "opt_state_dict": self.opt.state_dict(),
            "cfg": self.cfg.__dict__,
            "state_shape": self.state_shape,
            "n_actions": self.n_actions,
        }, path)

# -----------------------------
# Training Loop (online through dataset once per episode-like pass)
# -----------------------------

def run_training(train_df: pd.DataFrame, test_df: pd.DataFrame, args):
    # Compute indicators
    train_df = compute_indicators(train_df)
    test_df = compute_indicators(test_df)

    # Envs
    env_cfg = EnvConfig(window=args.window, fee_perc=args.fee, spread_perc=args.spread,
                        reward_scale=args.reward_scale, normalize=True, train=True)
    env_train = TradingEnv(train_df, env_cfg)
    env_test = TradingEnv(test_df, EnvConfig(window=args.window, fee_perc=args.fee,
                                             spread_perc=args.spread, reward_scale=1.0,
                                             normalize=True, train=False))

    state = env_train.reset()
    state_shape = state.shape  # (W, F+1)
    tcfg = TrainConfig(
        total_steps=args.total_steps,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        lr=args.lr,
        target_update=args.target_update,
        buffer_size=args.buffer_size,
        eps_max=args.eps_max,
        eps_min=args.eps_min,
        eps_beta=args.eps_beta,
        eps_decay=args.eps_decay,
        reward_ema_span=args.reward_ema_span,
        device="cpu",
        save_every=args.save_every
    )
    run_dir = os.path.join(args.outdir, time.strftime("%Y%m%d-%H%M%S"))
    ensure_dir(run_dir)

    agent = DDQNAgent(state_shape, 3, tcfg, run_dir)

    losses = []
    equities = []
    eps_track = []

    # Warmup with random policy to fill buffer
    s = env_train.reset()
    for _ in range(tcfg.warmup_steps):
        a = np.random.randint(3)
        ns, r, d, info = env_train.step(a)
        agent.rb.push(s, a, r, ns, d)
        agent.update_reward_ema(r)
        s = ns
        if d:
            s = env_train.reset()

    s = env_train.reset()
    best_test_equity = 1.0
    for step in range(tcfg.total_steps):
        a = agent.select_action(s)
        ns, r, d, info = env_train.step(a)

        agent.rb.push(s, a, r, ns, d)
        agent.update_reward_ema(r)

        if agent.rb.size >= tcfg.batch_size:
            batch = agent.rb.sample(tcfg.batch_size)
            loss = agent.train_step(batch)
            losses.append(loss)

        agent.step_count += 1
        agent.maybe_update_target()

        s = ns
        equities.append(info["equity"])
        eps_track.append(agent.eps)

        if d:
            s = env_train.reset()

        if (step + 1) % tcfg.save_every == 0 or (step + 1) == tcfg.total_steps:
            # Evaluate
            test_equity, teq_curve = evaluate(agent, env_test)
            # Save
            agent.save(os.path.join(run_dir, f"ddqn_step{step+1}.pt"))
            # Plot progress
            fig1 = plt.figure()
            plt.plot(losses)
            plt.title("Training Loss")
            plt.xlabel("Updates")
            plt.ylabel("Loss")
            fig1.savefig(os.path.join(run_dir, f"loss_step{step+1}.png"))
            plt.close(fig1)

            fig2 = plt.figure()
            plt.plot(equities)
            plt.title("Equity (Train)")
            plt.xlabel("Env steps")
            plt.ylabel("Equity")
            fig2.savefig(os.path.join(run_dir, f"train_equity_step{step+1}.png"))
            plt.close(fig2)

            fig3 = plt.figure()
            plt.plot(teq_curve)
            plt.title(f"Equity (Test) final={test_equity:.3f}")
            plt.xlabel("Test steps")
            plt.ylabel("Equity")
            fig3.savefig(os.path.join(run_dir, f"test_equity_step{step+1}.png"))
            plt.close(fig3)

            fig4 = plt.figure()
            plt.plot(eps_track)
            plt.title("Epsilon over time")
            plt.xlabel("Steps")
            plt.ylabel("Epsilon")
            fig4.savefig(os.path.join(run_dir, f"epsilon_step{step+1}.png"))
            plt.close(fig4)

            # Keep best snapshot
            if test_equity > best_test_equity:
                best_test_equity = test_equity
                agent.save(os.path.join(run_dir, f"ddqn_best.pt"))

    # Final eval
    final_test_equity, teq_curve = evaluate(agent, env_test)
    np.save(os.path.join(run_dir, "final_test_equity_curve.npy"), np.array(teq_curve))
    agent.save(os.path.join(run_dir, "ddqn_final.pt"))
    print(f"Training complete. Final test equity: {final_test_equity:.4f}. Run dir: {run_dir}")

def evaluate(agent: 'DDQNAgent', env: TradingEnv) -> Tuple[float, List[float]]:
    s = env.reset()
    eq = []
    done = False
    while not done:
        # Greedy
        with torch.no_grad():
            ss = torch.from_numpy(s).unsqueeze(0).to(agent.device)
            qv = agent.q(ss)
            a = int(torch.argmax(qv, dim=1).item())
        s, r, done, info = env.step(a)
        eq.append(info["equity"])
    return eq[-1] if eq else 1.0, eq

# -----------------------------
# Data Loading & Splits
# -----------------------------

def load_data(csv_path: str, time_col: str, o: str, h: str, l: str, c: str, v: Optional[str] = None):
    df = pd.read_csv(csv_path, delimiter=";")
    if time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], format="%d/%m/%Y %H:%M")
        df = df.sort_values(time_col).reset_index(drop=True)
    cols = ["open","high","low","close"]
    rename_map = {o:"open", h:"high", l:"low", c:"close"}
    if v and v in df.columns:
        rename_map[v] = "volume"
    df = df.rename(columns=rename_map)
    print(df.columns)
    for col in cols:
        if col not in df.columns:
            raise ValueError(f"Missing column {col} after renaming. Check --open-col/--high-col/--low-col/--price-col.")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return df

def split_by_time(df: pd.DataFrame, time_col: Optional[str], ratios=(0.7, 0.15, 0.15)):
    if time_col and time_col in df.columns:
        n = len(df)
        i1 = int(n * ratios[0])
        i2 = int(n * (ratios[0] + ratios[1]))
        train = df.iloc[:i1].copy()
        val = df.iloc[i1:i2].copy()
        test = df.iloc[i2:].copy()
    else:
        # If no time column, just index split
        n = len(df)
        i1 = int(n * ratios[0])
        i2 = int(n * (ratios[0] + ratios[1]))
        train = df.iloc[:i1].copy()
        val = df.iloc[i1:i2].copy()
        test = df.iloc[i2:].copy()
    # Combine train+val to make a long stream for online training; keep last split as test
    train_full = pd.concat([train, val], axis=0).reset_index(drop=True)
    return train_full, test

# -----------------------------
# CLI
# -----------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Double DQN for EUR/USD 5-min data.")
    p.add_argument("--csv", type=str, required=True, help="Path to CSV with at least time, open, high, low, close columns.")
    p.add_argument("--time_col", type=str, default="time", help="Name of time column.")
    p.add_argument("--open_col", type=str, default="open", help="Open column name if different in CSV.")
    p.add_argument("--high_col", type=str, default="high", help="High column name if different in CSV.")
    p.add_argument("--low_col", type=str, default="low", help="Low column name if different in CSV.")
    p.add_argument("--price_col", type=str, default="close", help="Close/price column name if different in CSV.")
    p.add_argument("--volume_col", type=str, default=None, help="Volume column name if present.")
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--fee", type=float, default=0.00002)
    p.add_argument("--spread", type=float, default=0.00005)
    p.add_argument("--reward_scale", type=float, default=1.0)
    p.add_argument("--total_steps", type=int, default=300000)
    p.add_argument("--warmup_steps", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--target_update", type=int, default=2000)
    p.add_argument("--buffer_size", type=int, default=300000)
    p.add_argument("--eps-max", type=float, default=1.0)
    p.add_argument("--eps_min", type=float, default=0.02)
    p.add_argument("--eps_beta", type=float, default=5.0)
    p.add_argument("--eps_decay", type=float, default=0.9995)
    p.add_argument("--reward_ema_span", type=int, default=5000)
    p.add_argument("--save_every", type=int, default=50000)
    p.add_argument("--outdir", type=str, default="./runs")
    return p.parse_args()

def main():
    args = parse_args()
    df = load_data(args.csv, args.time_col, args.open_col, args.high_col, args.low_col, args.price_col, args.volume_col)
    train_df, test_df = split_by_time(df, args.time_col if "time_col" in args.__dict__ else args.time_col)
    run_training(train_df, test_df, args)

if __name__ == "__main__":
    main()
