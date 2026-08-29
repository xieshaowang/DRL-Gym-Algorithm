"""A small, dependency-light hierarchical reinforcement learning example.

The manager chooses a landmark (the key or the exit), while the worker chooses
primitive grid movements until that landmark is reached or the option times
out.  Both levels use tabular Q-learning, which keeps the example easy to run
and inspect.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

State = Tuple[int, int, int]


class KeyDoorEnv:
    """A Gymnasium-style grid world that requires collecting a key before exit.

    Actions are 0=up, 1=right, 2=down, 3=left.  ``reset`` and ``step`` use the
    Gymnasium return convention, but Gymnasium itself is not required.
    """

    ACTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
    ACTION_NAMES = ("up", "right", "down", "left")

    def __init__(self, size: int = 7, max_steps: int = 100, seed: Optional[int] = None):
        if size < 5:
            raise ValueError("size must be at least 5")
        self.size = size
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.start = (0, size - 1)
        self.key_pos = (size // 2, size // 2)
        self.door_pos = (size - 1, 0)
        # A wall with two gaps creates useful reusable navigation skills.
        self.walls = {
            (size // 2, y)
            for y in range(size)
            if y not in (1, size // 2, size - 2)
        }
        self.position = self.start
        self.has_key = False
        self.steps = 0

    @property
    def state(self) -> State:
        return self.position[0], self.position[1], int(self.has_key)

    def reset(self, *, seed: Optional[int] = None) -> Tuple[State, dict]:
        if seed is not None:
            self.rng.seed(seed)
        self.position = self.start
        self.has_key = False
        self.steps = 0
        return self.state, {"has_key": False}

    def step(self, action: int) -> Tuple[State, float, bool, bool, dict]:
        if action not in range(4):
            raise ValueError("action must be an integer from 0 to 3")
        dx, dy = self.ACTIONS[action]
        candidate = (self.position[0] + dx, self.position[1] + dy)
        blocked = not (0 <= candidate[0] < self.size and 0 <= candidate[1] < self.size)
        blocked = blocked or candidate in self.walls
        if not blocked:
            self.position = candidate

        reward = -0.02
        collected_key = self.position == self.key_pos and not self.has_key
        if collected_key:
            self.has_key = True
            reward += 0.25
        terminated = self.position == self.door_pos and self.has_key
        if terminated:
            reward += 1.0
        self.steps += 1
        truncated = self.steps >= self.max_steps and not terminated
        return self.state, reward, terminated, truncated, {
            "has_key": self.has_key,
            "collected_key": collected_key,
            "blocked": blocked,
        }

    def render(self) -> str:
        rows = []
        for y in range(self.size):
            row = []
            for x in range(self.size):
                pos = (x, y)
                symbol = "#" if pos in self.walls else "."
                if pos == self.key_pos and not self.has_key:
                    symbol = "K"
                if pos == self.door_pos:
                    symbol = "D"
                if pos == self.position:
                    symbol = "A"
                row.append(symbol)
            rows.append(" ".join(row))
        return "\n".join(rows)


@dataclass
class TrainingStats:
    episode_returns: List[float]
    successes: List[bool]
    episode_lengths: List[int]

    @property
    def success_rate(self) -> float:
        return statistics.fmean(self.successes) if self.successes else 0.0


class HierarchicalQLearning:
    """Two-level Q-learning using landmark-directed temporally extended actions."""

    KEY, DOOR = 0, 1

    def __init__(
        self,
        env: KeyDoorEnv,
        learning_rate: float = 0.25,
        discount: float = 0.97,
        manager_discount: float = 0.99,
        option_horizon: int = 30,
        seed: Optional[int] = None,
    ):
        self.env = env
        self.alpha = learning_rate
        self.gamma = discount
        self.manager_gamma = manager_discount
        self.option_horizon = option_horizon
        self.rng = random.Random(seed)
        self.manager_q: Dict[State, List[float]] = {}
        self.worker_q: Dict[Tuple[State, int], List[float]] = {}

    def _manager_values(self, state: State) -> List[float]:
        return self.manager_q.setdefault(state, [0.0, 0.0])

    def _worker_values(self, state: State, goal: int) -> List[float]:
        return self.worker_q.setdefault((state, goal), [0.0] * 4)

    def _choose(self, values: List[float], epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return self.rng.randrange(len(values))
        maximum = max(values)
        return self.rng.choice([index for index, value in enumerate(values) if value == maximum])

    def _goal_reached(self, goal: int) -> bool:
        if goal == self.KEY:
            return self.env.has_key
        return self.env.position == self.env.door_pos and self.env.has_key

    def _run_option(self, state: State, goal: int, epsilon: float, learn: bool):
        total_reward, steps, done = 0.0, 0, False
        for _ in range(self.option_horizon):
            action = self._choose(self._worker_values(state, goal), epsilon)
            next_state, external, terminated, truncated, _ = self.env.step(action)
            reached = self._goal_reached(goal)
            intrinsic = 1.0 if reached else -0.01
            if learn:
                values = self._worker_values(state, goal)
                bootstrap = 0.0 if reached or terminated or truncated else max(self._worker_values(next_state, goal))
                values[action] += self.alpha * (intrinsic + self.gamma * bootstrap - values[action])
            total_reward += external
            steps += 1
            state = next_state
            done = terminated or truncated
            if reached or done:
                break
        return state, total_reward, steps, done

    def train(self, episodes: int = 2000, epsilon_start: float = 1.0, epsilon_end: float = 0.05) -> TrainingStats:
        returns, successes, lengths = [], [], []
        for episode in range(episodes):
            state, _ = self.env.reset()
            epsilon = epsilon_end + (epsilon_start - epsilon_end) * max(0.0, 1.0 - episode / max(1, episodes * 0.8))
            episode_return, episode_steps, done = 0.0, 0, False
            while not done:
                goal = self._choose(self._manager_values(state), epsilon)
                next_state, reward, duration, done = self._run_option(state, goal, epsilon, True)
                # SMDP Q-learning discounts over the duration of the option.
                bootstrap = 0.0 if done else (self.manager_gamma ** duration) * max(self._manager_values(next_state))
                values = self._manager_values(state)
                values[goal] += self.alpha * (reward + bootstrap - values[goal])
                state, episode_return = next_state, episode_return + reward
                episode_steps += duration
            returns.append(episode_return)
            successes.append(self.env.position == self.env.door_pos and self.env.has_key)
            lengths.append(episode_steps)
        return TrainingStats(returns, successes, lengths)

    def evaluate(self, episodes: int = 100) -> TrainingStats:
        returns, successes, lengths = [], [], []
        for _ in range(episodes):
            state, _ = self.env.reset()
            total, length, done = 0.0, 0, False
            while not done:
                goal = self._choose(self._manager_values(state), 0.0)
                state, reward, duration, done = self._run_option(state, goal, 0.0, False)
                total, length = total + reward, length + duration
            returns.append(total)
            successes.append(self.env.position == self.env.door_pos and self.env.has_key)
            lengths.append(length)
        return TrainingStats(returns, successes, lengths)

    def save(self, path: str | Path) -> None:
        payload = {
            "manager": {str(key): value for key, value in self.manager_q.items()},
            "worker": {str(key): value for key, value in self.worker_q.items()},
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train hierarchical Q-learning in KeyDoorEnv")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save", type=Path, default=Path("hierarchical_q_tables.json"))
    args = parser.parse_args(argv)

    env = KeyDoorEnv(seed=args.seed)
    agent = HierarchicalQLearning(env, seed=args.seed)
    training = agent.train(args.episodes)
    evaluation = agent.evaluate(args.eval_episodes)
    agent.save(args.save)
    recent_success = statistics.fmean(training.successes[-100:]) if training.successes else 0.0
    print(f"training success (last 100): {recent_success:.1%}")
    print(f"evaluation success: {evaluation.success_rate:.1%}")
    mean_length = statistics.fmean(evaluation.episode_lengths) if evaluation.episode_lengths else 0.0
    print(f"mean evaluation length: {mean_length:.1f}")
    print(f"Q tables saved to: {args.save}")


if __name__ == "__main__":
    main()
