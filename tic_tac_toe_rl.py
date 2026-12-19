"""Complete Reinforcement Learning Solution for Tic-Tac-Toe using Tabular Q-Learning.

Features:
- Canonical MDP environment (current player = +1, opponent = -1, empty = 0) so a
  single Q-table learns to play effectively as both Player X (first) and Player O (second).
- Mixed-opponent training curriculum (Random + Self-Play) with epsilon-greedy exploration
  and exponential decay, plus an ablation comparing Random-only vs. Self-Play-only vs.
  Mixed-opponent training.
- Rigorous evaluation against Random, Tactical (1-ply heuristic), and Optimal Minimax
  opponents across 1,000 games per matchup (both as X and as O).
- Publication-quality plots saved to outputs/:
  1. learning_curve.png      - Episode reward moving average, outcome rates, & eval checkpoints
  2. evaluation_summary.png  - Untrained vs. trained agent across opponents (X and O)
  3. q_value_heatmap.png     - Learned Q-values for opening and tactical board states
  4. demo_games.png          - Step-by-step board trajectories of trained agent gameplay
- Reproducible console gameplay demonstrations and JSON metrics export.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

# ---------------------------------------------------------------------------
# Constants & Winning Patterns
# ---------------------------------------------------------------------------

EMPTY = 0
PLAYER_X = 1
PLAYER_O = -1

WIN_LINES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)

Board = Tuple[int, ...]
PolicyFn = Callable[[Board, int, random.Random], int]


# ---------------------------------------------------------------------------
# 1. Environment Definition (MDP)
# ---------------------------------------------------------------------------

def check_winner(board: Board) -> Optional[int]:
    """Return PLAYER_X (1), PLAYER_O (-1), 0 for draw, or None if ongoing."""
    for a, b, c in WIN_LINES:
        line_sum = board[a] + board[b] + board[c]
        if line_sum == 3:
            return PLAYER_X
        if line_sum == -3:
            return PLAYER_O
    if EMPTY not in board:
        return 0
    return None


def available_actions(board: Board) -> List[int]:
    """Return indices (0..8) of empty cells."""
    return [i for i, v in enumerate(board) if v == EMPTY]


def canonical_state(board: Board, player: int) -> Board:
    """Encode board from `player`'s perspective: self=+1, opponent=-1, empty=0."""
    if player == PLAYER_X:
        return board
    return tuple(-v for v in board)


def format_board(board: Board) -> str:
    """Pretty ASCII rendering of a 3x3 Tic-Tac-Toe board."""
    symbols = {PLAYER_X: "X", PLAYER_O: "O", EMPTY: "."}
    rows = []
    for r in range(3):
        cells = [symbols[board[3 * r + c]] for c in range(3)]
        rows.append(f" {cells[0]} | {cells[1]} | {cells[2]} ")
    return "\n---+---+---\n".join(rows)


class TicTacToeEnv:
    """Turn-based 3x3 Tic-Tac-Toe environment.

    Rewards are defined from the perspective of the moving player:
      - Win:          +1.0
      - Draw:          0.0
      - Loss:         -1.0 (assigned when the opponent wins on their reply)
      - Ongoing move:  0.0
      - Invalid move: -1.0 (ends episode immediately; prevented during normal play)
    """

    REWARD_WIN = 1.0
    REWARD_DRAW = 0.0
    REWARD_LOSS = -1.0
    REWARD_STEP = 0.0
    REWARD_INVALID = -1.0

    def __init__(self) -> None:
        self.board: Board = (EMPTY,) * 9
        self.current_player: int = PLAYER_X
        self.done: bool = False
        self.winner: Optional[int] = None

    def reset(self) -> Board:
        self.board = (EMPTY,) * 9
        self.current_player = PLAYER_X
        self.done = False
        self.winner = None
        return self.board

    def legal_actions(self) -> List[int]:
        return available_actions(self.board)

    def step(self, action: int) -> Tuple[Board, float, bool, Dict[str, Optional[int]]]:
        """Apply `action` for `self.current_player`.

        Returns (next_board, reward_for_mover, done, info).
        """
        if self.done:
            raise RuntimeError("Cannot call step() on a finished episode.")
        if action < 0 or action > 8 or self.board[action] != EMPTY:
            self.done = True
            self.winner = -self.current_player
            return self.board, self.REWARD_INVALID, True, {"winner": self.winner, "invalid": 1}

        board_list = list(self.board)
        board_list[action] = self.current_player
        self.board = tuple(board_list)

        result = check_winner(self.board)
        if result is not None:
            self.done = True
            self.winner = result
            reward = self.REWARD_WIN if result == self.current_player else self.REWARD_DRAW
            return self.board, reward, True, {"winner": result, "invalid": 0}

        self.current_player = -self.current_player
        return self.board, self.REWARD_STEP, False, {"winner": None, "invalid": 0}


# ---------------------------------------------------------------------------
# Opponent Policies (Random, Tactical 1-ply, Exact Memoized Minimax)
# ---------------------------------------------------------------------------

def random_policy(board: Board, player: int, rng: random.Random) -> int:
    return rng.choice(available_actions(board))


def tactical_policy(board: Board, player: int, rng: random.Random) -> int:
    """Heuristic opponent: win if possible, else block opponent win, else center/corner/random."""
    legal = available_actions(board)

    # 1. Immediate win
    for a in legal:
        nxt = list(board)
        nxt[a] = player
        if check_winner(tuple(nxt)) == player:
            return a

    # 2. Block opponent's immediate win
    opp = -player
    for a in legal:
        nxt = list(board)
        nxt[a] = opp
        if check_winner(tuple(nxt)) == opp:
            return a

    # 3. Prefer center, then corners, then edges (randomly among ties)
    if 4 in legal:
        return 4
    corners = [c for c in (0, 2, 6, 8) if c in legal]
    if corners:
        return rng.choice(corners)
    return rng.choice(legal)


@lru_cache(maxsize=None)
def _minimax_value(canonical_board: Board) -> Tuple[int, Tuple[int, ...]]:
    """Return (best_value, best_actions) for the player represented by +1.

    Value is +1 (win), 0 (draw), -1 (loss) assuming optimal play by both sides.
    """
    winner = check_winner(canonical_board)
    if winner is not None:
        return winner, ()

    best_val = -2
    best_actions: List[int] = []
    for a in available_actions(canonical_board):
        nxt = list(canonical_board)
        nxt[a] = 1
        # Switch perspective: negate board so opponent becomes +1
        opp_board = tuple(-v for v in nxt)
        opp_val, _ = _minimax_value(opp_board)
        val = -opp_val
        if val > best_val:
            best_val = val
            best_actions = [a]
        elif val == best_val:
            best_actions.append(a)
    return best_val, tuple(best_actions)


def minimax_policy(board: Board, player: int, rng: random.Random) -> int:
    """Optimal Minimax opponent with random tie-breaking across equally optimal moves."""
    cboard = canonical_state(board, player)
    _, best_actions = _minimax_value(cboard)
    return rng.choice(best_actions)


# ---------------------------------------------------------------------------
# 2. Tabular Q-Learning Agent (Canonical Perspective)
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    episodes: int = 80_000
    alpha: float = 0.15
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.99993
    curriculum: str = "mixed"  # "random", "self_play", or "mixed"
    random_prob: float = 0.5   # Used when curriculum == "mixed"
    eval_interval: int = 4_000
    eval_games: int = 200
    seed: int = 42


class QLearningAgent:
    """Tabular Q-Learning agent operating on canonical Tic-Tac-Toe states."""

    def __init__(
        self,
        alpha: float = 0.15,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.99993,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.q_table: Dict[Board, np.ndarray] = {}

    def get_q_values(self, state: Board) -> np.ndarray:
        q = self.q_table.get(state)
        if q is None:
            q = np.zeros(9, dtype=np.float64)
            self.q_table[state] = q
        return q

    def choose_action(
        self,
        board: Board,
        player: int,
        rng: random.Random,
        explore: bool = True,
    ) -> int:
        legal = available_actions(board)
        if explore and rng.random() < self.epsilon:
            return rng.choice(legal)

        cstate = canonical_state(board, player)
        q_vals = self.q_table.get(cstate)
        if q_vals is None:
            return rng.choice(legal)

        max_q = max(q_vals[a] for a in legal)
        best = [a for a in legal if np.isclose(q_vals[a], max_q, atol=1e-12)]
        return rng.choice(best)

    def update(
        self,
        state: Board,
        action: int,
        reward: float,
        next_state: Optional[Board],
        done: bool,
    ) -> float:
        """Apply Bellman optimality update; return TD error."""
        q_vals = self.get_q_values(state)
        if done or next_state is None:
            target = reward
        else:
            next_legal = available_actions(next_state)
            next_q = self.get_q_values(next_state)
            max_next = max(next_q[a] for a in next_legal) if next_legal else 0.0
            target = reward + self.gamma * max_next

        td_error = target - q_vals[action]
        q_vals[action] += self.alpha * td_error
        return float(td_error)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def make_policy(self, explore: bool = False) -> PolicyFn:
        def _policy(board: Board, player: int, rng: random.Random) -> int:
            return self.choose_action(board, player, rng, explore=explore)

        return _policy


# ---------------------------------------------------------------------------
# Game Execution & Evaluation Helpers
# ---------------------------------------------------------------------------

def play_game(
    env: TicTacToeEnv,
    policy_x: PolicyFn,
    policy_o: PolicyFn,
    rng: random.Random,
    record: bool = False,
) -> Tuple[int, List[Tuple[Board, Optional[int], Optional[int]]]]:
    """Play one complete game.

    Returns (winner, history) where winner is +1 (X), -1 (O), or 0 (draw).
    History entries are (board_after_move, player_who_moved, action_taken).
    """
    board = env.reset()
    history: List[Tuple[Board, Optional[int], Optional[int]]] = []
    if record:
        history.append((board, None, None))

    while not env.done:
        player = env.current_player
        action = policy_x(board, player, rng) if player == PLAYER_X else policy_o(board, player, rng)
        board, _, _, _ = env.step(action)
        if record:
            history.append((board, player, action))

    assert env.winner is not None
    return env.winner, history


def evaluate_policy(
    agent_policy: PolicyFn,
    opponent_policy: PolicyFn,
    games: int,
    agent_as_x: bool,
    rng: random.Random,
) -> Dict[str, float]:
    """Evaluate `agent_policy` against `opponent_policy` for `games` episodes."""
    env = TicTacToeEnv()
    agent_mark = PLAYER_X if agent_as_x else PLAYER_O
    wins = draws = losses = 0

    for _ in range(games):
        if agent_as_x:
            winner, _ = play_game(env, agent_policy, opponent_policy, rng)
        else:
            winner, _ = play_game(env, opponent_policy, agent_policy, rng)

        if winner == agent_mark:
            wins += 1
        elif winner == 0:
            draws += 1
        else:
            losses += 1

    mean_reward = (wins * 1.0 + draws * 0.0 + losses * (-1.0)) / games
    return {
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": 100.0 * wins / games,
        "draw_rate": 100.0 * draws / games,
        "loss_rate": 100.0 * losses / games,
        "non_loss_rate": 100.0 * (wins + draws) / games,
        "mean_reward": mean_reward,
    }


def evaluate_agent_suite(
    policy: PolicyFn,
    games_per_matchup: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    """Evaluate a policy against Random, Tactical, and Minimax as both X and O."""
    rng = random.Random(seed)
    opponents = {
        "random": random_policy,
        "tactical": tactical_policy,
        "minimax": minimax_policy,
    }
    results: Dict[str, Dict[str, float]] = {}
    for opp_name, opp_fn in opponents.items():
        results[f"{opp_name}_as_X"] = evaluate_policy(policy, opp_fn, games_per_matchup, True, rng)
        results[f"{opp_name}_as_O"] = evaluate_policy(policy, opp_fn, games_per_matchup, False, rng)
    return results


# ---------------------------------------------------------------------------
# 3. Training Loop
# ---------------------------------------------------------------------------

def train_agent(cfg: TrainingConfig, track_checkpoints: bool = True) -> Tuple[QLearningAgent, Dict]:
    """Train a canonical Q-Learning agent and log learning curves & checkpoints."""
    rng = random.Random(cfg.seed)
    eval_rng = random.Random(cfg.seed + 10_000)
    env = TicTacToeEnv()
    agent = QLearningAgent(
        alpha=cfg.alpha,
        gamma=cfg.gamma,
        epsilon_start=cfg.epsilon_start,
        epsilon_end=cfg.epsilon_end,
        epsilon_decay=cfg.epsilon_decay,
    )

    episode_rewards = np.zeros(cfg.episodes, dtype=np.float32)
    episode_outcomes = np.zeros(cfg.episodes, dtype=np.int8)  # +1 win, 0 draw, -1 loss
    epsilons = np.zeros(cfg.episodes, dtype=np.float32)

    checkpoints: List[Dict] = []

    def _run_checkpoint(ep: int) -> None:
        greedy = agent.make_policy(explore=False)
        res_rand_x = evaluate_policy(greedy, random_policy, cfg.eval_games, True, eval_rng)
        res_rand_o = evaluate_policy(greedy, random_policy, cfg.eval_games, False, eval_rng)
        res_tact_x = evaluate_policy(greedy, tactical_policy, cfg.eval_games, True, eval_rng)
        res_tact_o = evaluate_policy(greedy, tactical_policy, cfg.eval_games, False, eval_rng)
        res_mini_x = evaluate_policy(greedy, minimax_policy, cfg.eval_games, True, eval_rng)
        res_mini_o = evaluate_policy(greedy, minimax_policy, cfg.eval_games, False, eval_rng)
        checkpoints.append(
            {
                "episode": ep,
                "epsilon": float(agent.epsilon),
                "q_states": len(agent.q_table),
                "random_mean_reward": 0.5 * (res_rand_x["mean_reward"] + res_rand_o["mean_reward"]),
                "random_win_rate": 0.5 * (res_rand_x["win_rate"] + res_rand_o["win_rate"]),
                "tactical_mean_reward": 0.5 * (res_tact_x["mean_reward"] + res_tact_o["mean_reward"]),
                "tactical_non_loss_rate": 0.5 * (res_tact_x["non_loss_rate"] + res_tact_o["non_loss_rate"]),
                "minimax_mean_reward": 0.5 * (res_mini_x["mean_reward"] + res_mini_o["mean_reward"]),
                "minimax_non_loss_rate": 0.5 * (res_mini_x["non_loss_rate"] + res_mini_o["non_loss_rate"]),
                "minimax_loss_rate": 0.5 * (res_mini_x["loss_rate"] + res_mini_o["loss_rate"]),
            }
        )

    if track_checkpoints:
        _run_checkpoint(0)

    for ep in range(1, cfg.episodes + 1):
        # Determine training mode for this episode
        if cfg.curriculum == "random":
            self_play = False
        elif cfg.curriculum == "self_play":
            self_play = True
        elif cfg.curriculum == "mixed":
            self_play = rng.random() >= cfg.random_prob
        else:
            raise ValueError(f"Unknown curriculum: {cfg.curriculum}")

        # Alternate agent side so X and O states are trained equally
        tracked_mark = PLAYER_X if (ep % 2 == 1) else PLAYER_O

        board = env.reset()
        # Store the last (canonical_state, action) taken by each player
        pending: Dict[int, Tuple[Board, int]] = {}

        while not env.done:
            player = env.current_player
            cstate = canonical_state(board, player)

            if self_play or player == tracked_mark:
                action = agent.choose_action(board, player, rng, explore=True)
                should_update = True
            else:
                action = random_policy(board, player, rng)
                should_update = False

            board_after, reward, done, _ = env.step(action)

            if done:
                if should_update:
                    # Mover won or drew immediately
                    agent.update(cstate, action, reward, None, True)
                # Update opponent's previous pending move if they lost or drew
                opp = -player
                if opp in pending:
                    opp_state, opp_action = pending[opp]
                    opp_reward = env.REWARD_LOSS if env.winner == player else env.REWARD_DRAW
                    agent.update(opp_state, opp_action, opp_reward, None, True)
            else:
                # Non-terminal move: `opp` now faces `board_after` and will move next.
                # Wait until `opp` moves to update the current mover's transition?
                # Even simpler & exact: once `player` moves into `board_after`, the *previous*
                # move made by `opp` has now transitioned to `canonical_state(board_after, opp)`!
                opp = -player
                if opp in pending:
                    opp_state, opp_action = pending[opp]
                    next_cstate_for_opp = canonical_state(board_after, opp)
                    agent.update(opp_state, opp_action, env.REWARD_STEP, next_cstate_for_opp, False)
                if should_update:
                    pending[player] = (cstate, action)

            board = board_after

        # Record episode reward/outcome from the tracked player's perspective
        if env.winner == tracked_mark:
            ep_outcome = 1
            ep_reward = env.REWARD_WIN
        elif env.winner == 0:
            ep_outcome = 0
            ep_reward = env.REWARD_DRAW
        else:
            ep_outcome = -1
            ep_reward = env.REWARD_LOSS

        episode_rewards[ep - 1] = ep_reward
        episode_outcomes[ep - 1] = ep_outcome
        epsilons[ep - 1] = agent.epsilon

        agent.decay_epsilon()

        if track_checkpoints and (ep % cfg.eval_interval == 0):
            _run_checkpoint(ep)

    logs = {
        "episode_rewards": episode_rewards,
        "episode_outcomes": episode_outcomes,
        "epsilons": epsilons,
        "checkpoints": checkpoints,
        "q_states": len(agent.q_table),
    }
    return agent, logs


# ---------------------------------------------------------------------------
# 4. Visualization Functions
# ---------------------------------------------------------------------------

def _rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(arr, kernel, mode="valid")


def _rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
    arr64 = arr.astype(np.float64)
    mean = _rolling_mean(arr64, window)
    sq_mean = _rolling_mean(arr64 ** 2, window)
    var = np.maximum(sq_mean - mean ** 2, 0.0)
    return np.sqrt(var)


def plot_learning_curve(logs: Dict, cfg: TrainingConfig, out_path: Path) -> None:
    """Create a 3-panel figure demonstrating learning progress over training episodes."""
    rewards = logs["episode_rewards"]
    outcomes = logs["episode_outcomes"]
    checkpoints = logs["checkpoints"]

    window_fast = 500
    window_slow = 2500
    x_fast = np.arange(window_fast, len(rewards) + 1)
    x_slow = np.arange(window_slow, len(rewards) + 1)

    rm_fast = _rolling_mean(rewards, window_fast)
    rm_slow = _rolling_mean(rewards, window_slow)
    rs_slow = _rolling_std(rewards, window_slow)

    wins_roll = _rolling_mean((outcomes == 1).astype(np.float64) * 100.0, window_slow)
    draws_roll = _rolling_mean((outcomes == 0).astype(np.float64) * 100.0, window_slow)
    losses_roll = _rolling_mean((outcomes == -1).astype(np.float64) * 100.0, window_slow)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.1), dpi=180)
    fig.suptitle(
        f"Tabular Q-Learning Training Progress — Tic-Tac-Toe ({cfg.episodes:,} Episodes, Mixed Curriculum)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Training Episode Reward (Moving Average)
    ax = axes[0]
    ax.plot(x_fast, rm_fast, color="#9ecae1", linewidth=0.9, alpha=0.8, label=f"Rolling Mean ({window_fast:,} ep)")
    ax.plot(x_slow, rm_slow, color="#08519c", linewidth=2.2, label=f"Rolling Mean ({window_slow:,} ep)")
    ax.fill_between(x_slow, rm_slow - 0.25 * rs_slow, rm_slow + 0.25 * rs_slow, color="#3182bd", alpha=0.14, label="±0.25 Std Band")
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, label="Zero Reward Baseline")
    ax.set_title("A. Episode Reward During Training")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward (+1 Win, 0 Draw, -1 Loss)")
    ax.set_ylim(-0.4, 0.9)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel B: Rolling Win / Draw / Loss Rates During Training
    ax = axes[1]
    ax.plot(x_slow, wins_roll, color="#2ca02c", linewidth=2.0, label="Win %")
    ax.plot(x_slow, draws_roll, color="#ff7f0e", linewidth=2.0, label="Draw %")
    ax.plot(x_slow, losses_roll, color="#d62728", linewidth=2.0, label="Loss %")
    ax.set_title(f"B. Training Outcome Rates ({window_slow:,}-ep Rolling)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Percentage of Episodes (%)")
    ax.set_ylim(0, 75)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel C: Greedy Evaluation Checkpoints (No Exploration)
    ax = axes[2]
    cp_ep = [c["episode"] for c in checkpoints]
    cp_rand = [c["random_win_rate"] for c in checkpoints]
    cp_tact = [c["tactical_non_loss_rate"] for c in checkpoints]
    cp_mini = [c["minimax_non_loss_rate"] for c in checkpoints]
    cp_eps = [c["epsilon"] * 100.0 for c in checkpoints]

    ax.plot(cp_ep, cp_rand, marker="o", markersize=4, linewidth=2.0, color="#2ca02c", label="vs Random (Win %)")
    ax.plot(cp_ep, cp_tact, marker="s", markersize=4, linewidth=2.0, color="#1f77b4", label="vs Tactical (Non-Loss %)")
    ax.plot(cp_ep, cp_mini, marker="^", markersize=4, linewidth=2.0, color="#9467bd", label="vs Minimax (Non-Loss %)")
    ax2 = ax.twinx()
    ax2.plot(cp_ep, cp_eps, linestyle=":", linewidth=1.6, color="#7f7f7f", label="Exploration ε (%)")
    ax2.set_ylabel("Exploration Rate ε (%)", color="#555555")
    ax2.set_ylim(0, 105)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    ax.set_title("C. Greedy Policy Evaluation Over Training")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 105)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_evaluation_summary(
    baseline_res: Dict[str, Dict[str, float]],
    trained_res: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    """Compare Untrained (Random) vs. Trained Q-Learning Agent across opponents & roles."""
    matchups = [
        ("random_as_X", "vs Random\n(Agent = X)"),
        ("random_as_O", "vs Random\n(Agent = O)"),
        ("tactical_as_X", "vs Tactical\n(Agent = X)"),
        ("tactical_as_O", "vs Tactical\n(Agent = O)"),
        ("minimax_as_X", "vs Minimax\n(Agent = X)"),
        ("minimax_as_O", "vs Minimax\n(Agent = O)"),
    ]
    labels = [m[1] for m in matchups]
    x = np.arange(len(matchups))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=180, sharey=True)
    fig.suptitle(
        "Evaluation Outcomes: Untrained Baseline vs. Trained Q-Learning Agent (1,000 Games Each)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    for ax, title, res in [
        (axes[0], "Untrained Agent (Random Policy Baseline)", baseline_res),
        (axes[1], "Trained Q-Learning Agent (Greedy, ε = 0)", trained_res),
    ]:
        wins = np.array([res[k]["win_rate"] for k, _ in matchups])
        draws = np.array([res[k]["draw_rate"] for k, _ in matchups])
        losses = np.array([res[k]["loss_rate"] for k, _ in matchups])

        b1 = ax.bar(x, wins, width=0.58, color="#2ca02c", label="Win %")
        b2 = ax.bar(x, draws, width=0.58, bottom=wins, color="#ffbf0e", label="Draw %")
        b3 = ax.bar(x, losses, width=0.58, bottom=wins + draws, color="#d62728", label="Loss %")

        for i in range(len(matchups)):
            if wins[i] >= 8:
                ax.text(i, wins[i] / 2, f"{wins[i]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            if draws[i] >= 8:
                ax.text(i, wins[i] + draws[i] / 2, f"{draws[i]:.1f}%", ha="center", va="center", color="#222222", fontsize=8, fontweight="bold")
            if losses[i] >= 8:
                ax.text(i, wins[i] + draws[i] + losses[i] / 2, f"{losses[i]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Percentage of Games (%)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(ablation_results: Dict[str, Dict[str, float]], out_path: Path) -> None:
    """Compare Random-only, Self-Play-only, and Mixed-curriculum Q-Learning agents."""
    curricula = list(ablation_results.keys())
    display_names = {
        "random": "Random-Only\nOpponent",
        "self_play": "Self-Play\nOnly",
        "mixed": "Mixed Curriculum\n(50% Rand / 50% Self)",
    }
    x = np.arange(len(curricula))
    width = 0.25

    rand_win = [0.5 * (ablation_results[c]["random_as_X"]["win_rate"] + ablation_results[c]["random_as_O"]["win_rate"]) for c in curricula]
    tact_nl = [0.5 * (ablation_results[c]["tactical_as_X"]["non_loss_rate"] + ablation_results[c]["tactical_as_O"]["non_loss_rate"]) for c in curricula]
    mini_nl = [0.5 * (ablation_results[c]["minimax_as_X"]["non_loss_rate"] + ablation_results[c]["minimax_as_O"]["non_loss_rate"]) for c in curricula]

    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=180)
    b1 = ax.bar(x - width, rand_win, width, label="vs Random (Avg Win %)", color="#2ca02c")
    b2 = ax.bar(x, tact_nl, width, label="vs Tactical (Avg Non-Loss %)", color="#1f77b4")
    b3 = ax.bar(x + width, mini_nl, width, label="vs Minimax (Avg Non-Loss %)", color="#9467bd")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax.set_title("Effect of Training Opponent Strategy on Generalization (80,000 Episodes Each)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Performance (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([display_names[c] for c in curricula], fontsize=10)
    ax.set_ylim(0, 113)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_q_value_heatmaps(agent: QLearningAgent, out_path: Path) -> None:
    """Visualize learned Q-values for 3 instructive canonical board positions."""
    states = [
        (
            "Opening Board (Empty)\nAgent to move (X)",
            (0, 0, 0, 0, 0, 0, 0, 0, 0),
        ),
        (
            "Immediate Win Opportunity\nAgent (+1) has 0 & 1 → Play 2!",
            (1, 1, 0, -1, -1, 0, 0, 0, 0),
        ),
        (
            "Critical Block Required\nOpponent (-1) has 0 & 4 → Play 8!",
            (-1, 1, 0, 0, -1, 0, 1, 0, 0),
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6), dpi=180)
    fig.suptitle("Interpretability: Learned Q-Values Q(s, a) Across Key Board States", fontsize=13.5, fontweight="bold", y=1.02)

    cmap = plt.cm.RdYlGn

    for ax, (title, board) in zip(axes, states):
        q_vals = agent.get_q_values(board)
        mat = np.full((3, 3), np.nan)
        for idx, val in enumerate(board):
            if val == EMPTY:
                mat[idx // 3, idx % 3] = q_vals[idx]

        # Color scale symmetric around 0 in [-1, 1]
        im = ax.imshow(mat, cmap=cmap, vmin=-1.0, vmax=1.0)
        best_legal = max(available_actions(board), key=lambda a: q_vals[a])

        for r in range(3):
            for c in range(3):
                idx = 3 * r + c
                cell = board[idx]
                if cell == PLAYER_X:
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#e8f1fa", edgecolor="#333333", linewidth=1.2))
                    ax.text(c, r, "X", ha="center", va="center", fontsize=22, fontweight="bold", color="#1f4e79")
                elif cell == PLAYER_O:
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#fdeceb", edgecolor="#333333", linewidth=1.2))
                    ax.text(c, r, "O", ha="center", va="center", fontsize=22, fontweight="bold", color="#b22222")
                else:
                    q = q_vals[idx]
                    edge = "#000000" if idx == best_legal else "#666666"
                    lw = 2.8 if idx == best_legal else 1.0
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=edge, linewidth=lw))
                    label = f"{q:+.2f}"
                    if idx == best_legal:
                        label += "\n★ BEST"
                    txt_color = "#ffffff" if abs(q) >= 0.72 else "#111111"
                    ax.text(c, r, label, ha="center", va="center", fontsize=9.8, fontweight="bold" if idx == best_legal else "normal", color=txt_color)

        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.add_patch(Rectangle((-0.5, -0.5), 3, 3, fill=False, edgecolor="#333333", linewidth=1.4, clip_on=False))
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.025)
    cbar.set_label("Learned Action Value Q(s, a)")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _draw_mini_board(ax: plt.Axes, board: Board, last_action: Optional[int], title: str, win_line: Optional[Tuple[int, int, int]] = None) -> None:
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_aspect("equal")
    ax.axis("off")

    # Background and highlighted last move
    ax.add_patch(Rectangle((0, 0), 3, 3, facecolor="#fafafa", edgecolor="#222222", linewidth=1.6))
    if last_action is not None:
        r, c = divmod(last_action, 3)
        y = 2 - r
        ax.add_patch(Rectangle((c, y), 1, 1, facecolor="#fff3cd", edgecolor="none"))

    if win_line is not None:
        for idx in win_line:
            r, c = divmod(idx, 3)
            y = 2 - r
            ax.add_patch(Rectangle((c, y), 1, 1, facecolor="#d4edda", edgecolor="none"))

    # Grid lines
    for k in (1, 2):
        ax.plot([k, k], [0, 3], color="#444444", linewidth=1.2)
        ax.plot([0, 3], [k, k], color="#444444", linewidth=1.2)

    # Marks
    for idx, val in enumerate(board):
        r, c = divmod(idx, 3)
        cx, cy = c + 0.5, 2.5 - r
        if val == PLAYER_X:
            d = 0.27
            ax.plot([cx - d, cx + d], [cy - d, cy + d], color="#1f4e79", linewidth=2.6, solid_capstyle="round")
            ax.plot([cx - d, cx + d], [cy + d, cy - d], color="#1f4e79", linewidth=2.6, solid_capstyle="round")
        elif val == PLAYER_O:
            ax.add_patch(Circle((cx, cy), 0.28, fill=False, edgecolor="#c0392b", linewidth=2.6))

    ax.set_title(title, fontsize=8.0, pad=3)


def _find_win_line(board: Board) -> Optional[Tuple[int, int, int]]:
    for line in WIN_LINES:
        s = board[line[0]] + board[line[1]] + board[line[2]]
        if abs(s) == 3:
            return line
    return None


def plot_demo_games(games: List[Tuple[str, int, List[Tuple[Board, Optional[int], Optional[int]]]]], out_path: Path) -> None:
    """Plot step-by-step board progression for illustrative gameplay demonstrations."""
    max_steps = max(len(g[2]) for g in games)
    n_rows = len(games)

    fig, axes = plt.subplots(n_rows, max_steps, figsize=(1.75 * max_steps, 2.35 * n_rows + 0.6), dpi=180)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    fig.suptitle("Demonstration Games: Trained Q-Learning Agent Playing Tic-Tac-Toe", fontsize=13.5, fontweight="bold", x=0.56, y=0.98)

    for row_idx, (row_title, winner, history) in enumerate(games):
        for col_idx in range(max_steps):
            ax = axes[row_idx, col_idx]
            if col_idx >= len(history):
                ax.axis("off")
                continue

            board, player, action = history[col_idx]
            if col_idx == 0:
                step_label = "Start"
            else:
                mark = "X" if player == PLAYER_X else "O"
                step_label = f"M{col_idx}: {mark}→{action}"

            win_line = _find_win_line(board) if col_idx == len(history) - 1 else None
            _draw_mini_board(ax, board, action, step_label, win_line=win_line)

            if col_idx == len(history) - 1:
                outcome_txt = "X Wins" if winner == PLAYER_X else ("O Wins" if winner == PLAYER_O else "Draw")
                ax.text(1.5, -0.32, outcome_txt, ha="center", va="top", fontsize=8.3, fontweight="bold",
                        color="#2ca02c" if outcome_txt != "Draw" else "#555555")

        axes[row_idx, 0].text(
            -0.35, 1.5, row_title,
            ha="right", va="center", rotation=0,
            fontsize=9.2, fontweight="bold", transform=axes[row_idx, 0].transData,
        )

    fig.subplots_adjust(left=0.22, right=0.98, top=0.89, bottom=0.06, wspace=0.14, hspace=0.42)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Demonstrations & Main Pipeline
# ---------------------------------------------------------------------------

def find_demo_game(
    policy_x: PolicyFn,
    policy_o: PolicyFn,
    desired_winner: Optional[int],
    seed: int,
    max_tries: int = 200,
) -> Tuple[int, List[Tuple[Board, Optional[int], Optional[int]]]]:
    """Run games deterministically until finding one matching `desired_winner` (if set)."""
    rng = random.Random(seed)
    env = TicTacToeEnv()
    last = (0, [])
    for _ in range(max_tries):
        winner, history = play_game(env, policy_x, policy_o, rng, record=True)
        last = (winner, history)
        if desired_winner is None or winner == desired_winner:
            return winner, history
    return last


def print_demo_game(title: str, winner: int, history: List[Tuple[Board, Optional[int], Optional[int]]]) -> None:
    print(f"\n{'=' * 60}")
    print(title)
    print(f"{'=' * 60}")
    for step_idx, (board, player, action) in enumerate(history):
        if step_idx == 0:
            print("Initial Board:")
        else:
            mark = "X" if player == PLAYER_X else "O"
            r, c = divmod(action, 3)
            print(f"\nMove {step_idx}: Player {mark} plays cell {action} (row {r}, col {c})")
        print(format_board(board))
    result_str = "Player X Wins!" if winner == PLAYER_X else ("Player O Wins!" if winner == PLAYER_O else "Game Ended in a Draw!")
    print(f"\n>>> Final Outcome: {result_str}")


def print_eval_table(title: str, results: Dict[str, Dict[str, float]]) -> None:
    print(f"\n{title}")
    print("-" * 78)
    print(f"{'Matchup':<22} {'Win %':>8} {'Draw %':>8} {'Loss %':>8} {'Non-Loss %':>12} {'Avg R':>8}")
    print("-" * 78)
    for key, stats in results.items():
        print(
            f"{key:<22} {stats['win_rate']:>7.1f}% {stats['draw_rate']:>7.1f}% "
            f"{stats['loss_rate']:>7.1f}% {stats['non_loss_rate']:>11.1f}% {stats['mean_reward']:>8.3f}"
        )
    print("-" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate a Q-Learning agent for Tic-Tac-Toe.")
    parser.add_argument("--episodes", type=int, default=80_000, help="Number of training episodes.")
    parser.add_argument("--eval-games", type=int, default=1_000, help="Final evaluation games per matchup.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Directory to save plots and artifacts.")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip curriculum ablation comparison.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainingConfig(
        episodes=args.episodes,
        alpha=0.15,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.99993,
        curriculum="mixed",
        random_prob=0.5,
        eval_interval=max(1, args.episodes // 20),
        eval_games=200,
        seed=args.seed,
    )

    print("=== Training Tabular Q-Learning Agent for Tic-Tac-Toe ===")
    print(f"Episodes: {cfg.episodes:,} | alpha={cfg.alpha} | gamma={cfg.gamma} | "
          f"eps: {cfg.epsilon_start}->{cfg.epsilon_end} (decay={cfg.epsilon_decay}) | curriculum={cfg.curriculum}")

    agent, logs = train_agent(cfg, track_checkpoints=True)
    print(f"Training complete! Learned Q-table contains {len(agent.q_table):,} unique canonical states.")

    # Save trained Q-table
    model_path = out_dir / "q_table.pkl"
    with model_path.open("wb") as f:
        pickle.dump(agent.q_table, f)

    # Final evaluation: Untrained (random) baseline vs Trained Q-Learning Agent
    baseline_res = evaluate_agent_suite(random_policy, args.eval_games, seed=args.seed + 100)
    trained_res = evaluate_agent_suite(agent.make_policy(explore=False), args.eval_games, seed=args.seed + 200)

    print_eval_table(f"Untrained Baseline (Random) — {args.eval_games:,} games/matchup", baseline_res)
    print_eval_table(f"Trained Q-Learning Agent (Greedy) — {args.eval_games:,} games/matchup", trained_res)

    # Print key checkpoint progression
    print("\nTraining Progression (Greedy Evaluation Checkpoints):")
    print("-" * 80)
    print(f"{'Episode':>9} {'eps':>7} {'States':>8} {'Rand Win%':>11} {'Tact NL%':>10} {'Mini NL%':>10} {'Mini Loss%':>11}")
    print("-" * 80)
    step = max(1, len(logs["checkpoints"]) // 10)
    for idx, cp in enumerate(logs["checkpoints"]):
        if idx % step == 0 or idx == len(logs["checkpoints"]) - 1:
            print(
                f"{cp['episode']:>9,} {cp['epsilon']:>7.3f} {cp['q_states']:>8,} "
                f"{cp['random_win_rate']:>10.1f}% {cp['tactical_non_loss_rate']:>9.1f}% "
                f"{cp['minimax_non_loss_rate']:>9.1f}% {cp['minimax_loss_rate']:>10.1f}%"
            )
    print("-" * 80)

    # Curriculum ablation study
    ablation_res: Dict[str, Dict[str, Dict[str, float]]] = {}
    if not args.skip_ablation:
        print("\n=== Running Training Curriculum Ablation ===")
        for curr in ("random", "self_play", "mixed"):
            if curr == "mixed":
                ablation_res[curr] = trained_res
                continue
            ab_cfg = TrainingConfig(
                episodes=cfg.episodes,
                alpha=cfg.alpha,
                gamma=cfg.gamma,
                epsilon_start=cfg.epsilon_start,
                epsilon_end=cfg.epsilon_end,
                epsilon_decay=cfg.epsilon_decay,
                curriculum=curr,
                seed=cfg.seed,
            )
            ab_agent, _ = train_agent(ab_cfg, track_checkpoints=False)
            ab_eval = evaluate_agent_suite(ab_agent.make_policy(explore=False), args.eval_games, seed=args.seed + 200)
            ablation_res[curr] = ab_eval
            print(f"Curriculum '{curr}': states={len(ab_agent.q_table):,}, "
                  f"rand_win={0.5*(ab_eval['random_as_X']['win_rate']+ab_eval['random_as_O']['win_rate']):.1f}%, "
                  f"tact_NL={0.5*(ab_eval['tactical_as_X']['non_loss_rate']+ab_eval['tactical_as_O']['non_loss_rate']):.1f}%, "
                  f"mini_NL={0.5*(ab_eval['minimax_as_X']['non_loss_rate']+ab_eval['minimax_as_O']['non_loss_rate']):.1f}%")
        plot_ablation_comparison(ablation_res, out_dir / "ablation_comparison.png")

    # Generate reward/evaluation/interpretability plots
    plot_learning_curve(logs, cfg, out_dir / "learning_curve.png")
    plot_evaluation_summary(baseline_res, trained_res, out_dir / "evaluation_summary.png")
    plot_q_value_heatmaps(agent, out_dir / "q_value_heatmap.png")

    # Generate & print gameplay demonstrations
    greedy = agent.make_policy(explore=False)
    g1_w, g1_h = find_demo_game(greedy, random_policy, desired_winner=PLAYER_X, seed=args.seed + 1)
    g2_w, g2_h = find_demo_game(random_policy, greedy, desired_winner=PLAYER_O, seed=args.seed + 7)
    g3_w, g3_h = find_demo_game(greedy, minimax_policy, desired_winner=0, seed=args.seed + 13)

    demo_games = [
        ("Game 1:\nAgent (X) vs\nRandom (O)", g1_w, g1_h),
        ("Game 2:\nRandom (X) vs\nAgent (O)", g2_w, g2_h),
        ("Game 3:\nAgent (X) vs\nMinimax (O)", g3_w, g3_h),
    ]
    plot_demo_games(demo_games, out_dir / "demo_games.png")

    for title, winner, history in demo_games:
        print_demo_game(title.replace("\n", " "), winner, history)

    # Export key metrics to JSON
    opening_q = agent.get_q_values((0,) * 9).round(4).tolist()
    win_opp_q = agent.get_q_values((1, 1, 0, -1, -1, 0, 0, 0, 0)).round(4).tolist()
    block_q = agent.get_q_values((-1, 1, 0, 0, -1, 0, 1, 0, 0)).round(4).tolist()

    summary = {
        "config": {
            "episodes": cfg.episodes,
            "alpha": cfg.alpha,
            "gamma": cfg.gamma,
            "epsilon_start": cfg.epsilon_start,
            "epsilon_end": cfg.epsilon_end,
            "epsilon_decay": cfg.epsilon_decay,
            "curriculum": cfg.curriculum,
            "random_prob": cfg.random_prob,
            "seed": cfg.seed,
            "eval_games_per_matchup": args.eval_games,
        },
        "q_states_learned": len(agent.q_table),
        "checkpoints": logs["checkpoints"],
        "baseline_eval": baseline_res,
        "trained_eval": trained_res,
        "ablation_eval": ablation_res,
        "sample_q_values": {
            "empty_board": opening_q,
            "immediate_win_state": win_opp_q,
            "critical_block_state": block_q,
        },
        "demo_outcomes": {
            "agent_x_vs_random": g1_w,
            "random_x_vs_agent_o": g2_w,
            "agent_x_vs_minimax": g3_w,
        },
    }
    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved all outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
