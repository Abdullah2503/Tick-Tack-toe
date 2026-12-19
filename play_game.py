#!/usr/bin/env python3
"""Presentable Terminal Game for the Tabular Q-Learning Tic-Tac-Toe Project.

Features:
- Loads the trained Q-table from outputs/q_table.pkl (or trains one if missing).
- Multiple modes:
    1. Human vs Q-Learning Agent (4,491 learned canonical states)
    2. Human vs Tactical (1-ply heuristic)
    3. Human vs Minimax (exact optimal solver)
    4. Human vs Random
    5. Human vs Human (local 2-player)
    6. Watch AI vs AI live demo match (with step-by-step animation)
    7. View trained evaluation & ablation summary table (from outputs/results.json)
- Side selection (X / O / Random), move hint (h), live Q-value view (v),
  session scoreboard & streak tracking, rematch flow, and clean input validation.
- ANSI color support with automatic Windows VT enabling and safe ASCII fallback.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pickle
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from tic_tac_toe_rl import (  # noqa: E402
    EMPTY,
    PLAYER_O,
    PLAYER_X,
    WIN_LINES,
    Board,
    PolicyFn,
    QLearningAgent,
    TicTacToeEnv,
    TrainingConfig,
    _minimax_value,
    available_actions,
    canonical_state,
    check_winner,
    minimax_policy,
    random_policy,
    tactical_policy,
    train_agent,
)

# ---------------------------------------------------------------------------
# Terminal Styling & Capabilities
# ---------------------------------------------------------------------------


def _enable_windows_ansi() -> bool:
    """Enable ANSI escape sequences on Windows 10/11 consoles."""
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)) == 0:
            return False
        enable_vt = 0x0004  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        if kernel32.SetConsoleMode(handle, mode.value | enable_vt) == 0:
            return False
        return True
    except Exception:
        return False


def _supports_utf8() -> bool:
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    return "utf" in enc


@dataclass
class Theme:
    enabled: bool = True
    unicode_box: bool = True

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("1;36", text)

    def red(self, text: str) -> str:
        return self._wrap("1;31", text)

    def green(self, text: str) -> str:
        return self._wrap("1;32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("1;33", text)

    def magenta(self, text: str) -> str:
        return self._wrap("1;35", text)

    def blue(self, text: str) -> str:
        return self._wrap("1;34", text)

    def win_cell(self, text: str) -> str:
        return self._wrap("1;97;42", text)

    def last_cell(self, text: str) -> str:
        return self._wrap("1;30;43", text)

    def err(self, text: str) -> str:
        return self._wrap("1;31", text)

    def rule(self, width: int = 62) -> str:
        ch = "─" if self.unicode_box else "-"
        return self.dim(ch * width)


def clear_screen(enabled: bool) -> None:
    if not enabled or not sys.stdout.isatty():
        return
    if os.name == "nt":
        os.system("cls")
    else:
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# Model Loading & Board Helpers
# ---------------------------------------------------------------------------

OPPONENT_LABELS: Dict[str, str] = {
    "q": "Q-Learning Agent",
    "tactical": "Tactical (1-ply)",
    "minimax": "Minimax (Optimal)",
    "random": "Random",
    "pvp": "Human (Player 2)",
}


def find_win_line(board: Board) -> Tuple[int, ...]:
    for line in WIN_LINES:
        s = board[line[0]] + board[line[1]] + board[line[2]]
        if abs(s) == 3:
            return line
    return ()


def load_agent(
    model_path: Path,
    results_path: Path,
    theme: Theme,
    allow_train: bool = True,
) -> Tuple[QLearningAgent, Optional[dict]]:
    agent = QLearningAgent()
    results: Optional[dict] = None

    if results_path.is_file():
        try:
            with results_path.open("r", encoding="utf-8") as f:
                results = json.load(f)
        except Exception:
            results = None

    if model_path.is_file():
        with model_path.open("rb") as f:
            q_table = pickle.load(f)
        if not isinstance(q_table, dict):
            raise ValueError(f"Invalid Q-table format in {model_path}")
        agent.q_table = q_table
        return agent, results

    if not allow_train:
        raise FileNotFoundError(
            f"Trained Q-table not found at {model_path}. Run 'python tic_tac_toe_rl.py' first."
        )

    print(theme.yellow(f"\n[!] Trained Q-table not found at {model_path}."))
    print("Training a fresh Tabular Q-Learning agent (80,000 episodes)...")
    cfg = TrainingConfig(episodes=80_000, curriculum="mixed", seed=42)
    agent, _ = train_agent(cfg, track_checkpoints=False)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as f:
        pickle.dump(agent.q_table, f)
    print(theme.green(f"Saved trained Q-table ({len(agent.q_table):,} states) to {model_path}.\n"))
    return agent, results


def make_policy(key: str, agent: QLearningAgent) -> PolicyFn:
    if key == "q":
        return agent.make_policy(explore=False)
    if key == "tactical":
        return tactical_policy
    if key == "minimax":
        return minimax_policy
    if key == "random":
        return random_policy
    raise ValueError(f"Unknown policy key: {key}")


def describe_q_choice(
    agent: QLearningAgent, board: Board, player: int, action: int
) -> Optional[str]:
    cs = canonical_state(board, player)
    q_vals = agent.q_table.get(cs)
    if q_vals is None:
        return None
    legal = available_actions(board)
    chosen_q = float(q_vals[action])
    others = [float(q_vals[a]) for a in legal if a != action]
    if others:
        runner_up = max(others)
        return f"Q(s,{action}) = {chosen_q:+.3f} (next best {runner_up:+.3f})"
    return f"Q(s,{action}) = {chosen_q:+.3f}"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_banner(theme: Theme, q_state_count: int) -> None:
    width = 62
    if theme.unicode_box:
        top = f"╔{'═' * (width - 2)}╗"
        bot = f"╚{'═' * (width - 2)}╝"
        title = "TIC-TAC-TOE  ·  TABULAR Q-LEARNING ARCADE"
        sub = f"Trained Agent: {q_state_count:,} canonical states  |  Terminal Edition"
        print(theme.cyan(top))
        print(theme.cyan("║") + theme.bold(title.center(width - 2)) + theme.cyan("║"))
        print(theme.cyan("║") + theme.dim(sub.center(width - 2)) + theme.cyan("║"))
        print(theme.cyan(bot))
    else:
        print("=" * width)
        print("TIC-TAC-TOE - TABULAR Q-LEARNING ARCADE".center(width))
        print(f"Trained Agent: {q_state_count:,} canonical states | Terminal Edition".center(width))
        print("=" * width)


def _format_cell_lines(
    val: int, idx: int, is_win: bool, is_last: bool, theme: Theme
) -> str:
    if val == PLAYER_X:
        if is_win:
            return theme.win_cell("  X  ")
        if is_last:
            return theme.last_cell("  X  ")
        return f"  {theme.cyan('X')}  "
    if val == PLAYER_O:
        if is_win:
            return theme.win_cell("  O  ")
        if is_last:
            return theme.last_cell("  O  ")
        return f"  {theme.red('O')}  "
    return f"  {theme.dim(str(idx))}  "


def _build_q_panel(
    board: Board, player: int, agent: QLearningAgent, theme: Theme
) -> List[str]:
    cs = canonical_state(board, player)
    q_vals = agent.q_table.get(cs)
    legal = available_actions(board)
    mark = "X" if player == PLAYER_X else "O"
    lines: List[str] = [theme.bold(f"Q-Values (as {mark})")]
    if q_vals is None:
        lines.append(theme.dim("  Unseen state in Q-table"))
        return lines
    if not legal:
        lines.append(theme.dim("  Terminal state"))
        return lines

    best_q = max(float(q_vals[a]) for a in legal)
    for a in legal:
        q = float(q_vals[a])
        r, c = divmod(a, 3)
        bar_len = max(0, min(8, int(round((q + 1.0) * 4))))
        bar_ch = "█" if theme.unicode_box else "#"
        empty_ch = "·" if theme.unicode_box else "."
        bar = bar_ch * bar_len + empty_ch * (8 - bar_len)
        is_best = abs(q - best_q) <= 1e-12
        star = " *" if is_best else "  "
        entry = f"  [{a}] r{r}c{c}  {q:+.3f}  {bar}{star}"
        if is_best:
            lines.append(theme.green(entry))
        elif q < -0.25:
            lines.append(theme.dim(entry))
        else:
            lines.append(entry)
    return lines


def render_board_view(
    board: Board,
    last_action: Optional[int],
    win_line: Tuple[int, ...],
    theme: Theme,
    player_to_move: int,
    agent: QLearningAgent,
    show_q: bool,
    header: str = "",
    note: str = "",
    move_log: Sequence[str] = (),
) -> None:
    if header:
        print(theme.bold(header))
        print(theme.rule())

    if theme.unicode_box:
        top = "  ┌─────┬─────┬─────┐"
        mid = "  ├─────┼─────┼─────┤"
        bot = "  └─────┴─────┴─────┘"
        vbar = "│"
    else:
        top = "  +-----+-----+-----+"
        mid = "  +-----+-----+-----+"
        bot = "  +-----+-----+-----+"
        vbar = "|"

    board_lines: List[str] = [top]
    for r in range(3):
        cells = []
        for c in range(3):
            idx = 3 * r + c
            cells.append(
                _format_cell_lines(
                    board[idx],
                    idx,
                    is_win=idx in win_line,
                    is_last=(last_action == idx),
                    theme=theme,
                )
            )
        board_lines.append(f"  {vbar}" + vbar.join(cells) + vbar)
        if r < 2:
            board_lines.append(mid)
    board_lines.append(bot)

    side_lines: List[str] = []
    if show_q:
        side_lines = _build_q_panel(board, player_to_move, agent, theme)
    elif move_log:
        side_lines = [theme.bold("Move History")]
        recent = list(move_log)[-6:]
        for item in recent:
            side_lines.append(f"  {item}")

    print()
    total_rows = max(len(board_lines), len(side_lines))
    for i in range(total_rows):
        left = board_lines[i] if i < len(board_lines) else " " * 21
        right = side_lines[i] if i < len(side_lines) else ""
        if right:
            print(f"{left}    {right}")
        else:
            print(left)
    print()

    if note:
        print(f"  {note}\n")


def render_scoreboard(
    label_x: str,
    label_o: str,
    stats: Dict[str, int],
    theme: Theme,
) -> None:
    total = stats["x"] + stats["o"] + stats["draw"]
    win_pct = (100.0 * stats["x"] / total) if total else 0.0
    streak = stats["streak"]
    streak_txt = ""
    if streak > 1:
        streak_txt = f"  |  Streak: {stats['streak_who']} x{streak}"
    print(
        "  "
        + theme.dim("Score  ")
        + f"{theme.cyan(label_x + ' (X)')}: {stats['x']}   "
        + f"{theme.yellow('Draws')}: {stats['draw']}   "
        + f"{theme.red(label_o + ' (O)')}: {stats['o']}   "
        + theme.dim(f"({total} played{streak_txt}" + (f", X {win_pct:.0f}%" if total else "") + ")")
    )
    print(theme.rule())


def render_eval_summary(results: Optional[dict], theme: Theme) -> None:
    print(theme.bold("\nEvaluation Summary (1,000 Games per Matchup)"))
    print(theme.rule())
    if not results:
        print(theme.yellow("  outputs/results.json not found. Run 'python tic_tac_toe_rl.py' to generate metrics."))
        return

    state_count = results.get("q_states_learned", 0)
    print(f"  Q-Table States Learned: {theme.bold(f'{state_count:,}')}")
    cfg = results.get("config", {})
    print(
        theme.dim(
            f"  Episodes: {cfg.get('episodes', '?'):,}  |  "
            f"alpha={cfg.get('alpha', '?')}  gamma={cfg.get('gamma', '?')}  "
            f"curriculum={cfg.get('curriculum', '?')}  seed={cfg.get('seed', '?')}"
        )
    )

    for title, key in (
        ("Untrained Baseline (Random Policy)", "baseline_eval"),
        ("Trained Q-Learning Agent (Greedy, eps=0)", "trained_eval"),
    ):
        section = results.get(key)
        if not section:
            continue
        print(f"\n  {theme.bold(title)}")
        print(f"  {'Matchup':<18} {'Win %':>8} {'Draw %':>8} {'Loss %':>8} {'Non-Loss':>10} {'Avg R':>8}")
        print("  " + ("-" * 62))
        for mkey, s in section.items():
            print(
                f"  {mkey:<18} {s['win_rate']:>7.1f}% {s['draw_rate']:>7.1f}% "
                f"{s['loss_rate']:>7.1f}% {s['non_loss_rate']:>9.1f}% {s['mean_reward']:>8.3f}"
            )

    ablation = results.get("ablation_eval")
    if ablation:
        print(f"\n  {theme.bold('Curriculum Ablation (Avg across X & O)')}")
        print(f"  {'Curriculum':<14} {'vs Rand Win%':>14} {'vs Tact NL%':>14} {'vs Mini NL%':>14}")
        print("  " + ("-" * 58))
        for curr in ("random", "self_play", "mixed"):
            if curr not in ablation:
                continue
            d = ablation[curr]
            rw = 0.5 * (d["random_as_X"]["win_rate"] + d["random_as_O"]["win_rate"])
            tnl = 0.5 * (d["tactical_as_X"]["non_loss_rate"] + d["tactical_as_O"]["non_loss_rate"])
            mnl = 0.5 * (d["minimax_as_X"]["non_loss_rate"] + d["minimax_as_O"]["non_loss_rate"])
            print(f"  {curr:<14} {rw:>13.1f}% {tnl:>13.1f}% {mnl:>13.1f}%")
    print()


# ---------------------------------------------------------------------------
# Gameplay Loops
# ---------------------------------------------------------------------------


def _record_result(
    stats: Dict[str, int], winner: int, label_x: str, label_o: str
) -> None:
    if winner == PLAYER_X:
        stats["x"] += 1
        who = label_x
    elif winner == PLAYER_O:
        stats["o"] += 1
        who = label_o
    else:
        stats["draw"] += 1
        stats["streak"] = 0
        stats["streak_who"] = ""
        return

    if stats["streak_who"] == who:
        stats["streak"] += 1
    else:
        stats["streak_who"] = who
        stats["streak"] = 1


def _prompt_human_move(
    board: Board,
    player: int,
    player_name: str,
    opponent_key: str,
    agent: QLearningAgent,
    theme: Theme,
) -> Tuple[str, Optional[int]]:
    legal = available_actions(board)
    mark = "X" if player == PLAYER_X else "O"
    colored_mark = theme.cyan(mark) if player == PLAYER_X else theme.red(mark)
    while True:
        raw = input(
            f"  {player_name} ({colored_mark}) — enter cell [0-8] "
            f"{theme.dim('(h=hint, v=Q-table, m=menu, q=quit)')}: "
        ).strip().lower()

        if raw in ("q", "quit", "exit"):
            return "quit", None
        if raw in ("m", "menu"):
            return "menu", None
        if raw == "v":
            return "toggle_q", None
        if raw in ("h", "hint"):
            mm_val, mm_best = _minimax_value(canonical_state(board, player))
            outcome = "win" if mm_val > 0 else ("draw" if mm_val == 0 else "loss")
            q_hint = ""
            if opponent_key != "pvp":
                cs = canonical_state(board, player)
                qv = agent.q_table.get(cs)
                if qv is not None:
                    q_best = max(legal, key=lambda a: float(qv[a]))
                    q_hint = f"  |  Q-Agent prefers cell {q_best} (Q={float(qv[q_best]):+.3f})"
            print(
                theme.yellow(
                    f"  [Hint] Optimal Minimax move(s): {list(mm_best)} ({outcome}){q_hint}"
                )
            )
            continue

        if not raw.isdigit():
            print(theme.err("  Please enter a digit from 0 to 8 (or h / v / m / q)."))
            continue
        action = int(raw)
        if action < 0 or action > 8:
            print(theme.err("  Cell must be between 0 and 8."))
            continue
        if board[action] != EMPTY:
            print(theme.err(f"  Cell {action} is already occupied. Choose from {legal}."))
            continue
        return "move", action


def play_match(
    opponent_key: str,
    human_side: int,
    agent: QLearningAgent,
    rng: random.Random,
    theme: Theme,
    show_q: bool,
    delay: float,
    do_clear: bool,
    stats: Dict[str, int],
) -> Tuple[str, bool]:
    env = TicTacToeEnv()
    board = env.reset()
    last_action: Optional[int] = None
    last_note = "Pick any cell 0-8 to begin."
    move_log: List[str] = []

    if opponent_key == "pvp":
        name_x, name_o = "Player 1", "Player 2"
        ai_policy = None
    else:
        ai_name = OPPONENT_LABELS[opponent_key]
        ai_policy = make_policy(opponent_key, agent)
        if human_side == PLAYER_X:
            name_x, name_o = "You", ai_name
        else:
            name_x, name_o = ai_name, "You"

    move_num = 0
    while not env.done:
        player = env.current_player
        is_human = opponent_key == "pvp" or player == human_side
        current_name = name_x if player == PLAYER_X else name_o
        mark = "X" if player == PLAYER_X else "O"

        if is_human:
            clear_screen(do_clear)
            render_banner(theme, len(agent.q_table))
            render_scoreboard(name_x, name_o, stats, theme)
            render_board_view(
                board=board,
                last_action=last_action,
                win_line=(),
                theme=theme,
                player_to_move=player,
                agent=agent,
                show_q=show_q,
                header=f"Match: {name_x} (X) vs {name_o} (O)  |  Move {move_num + 1}",
                note=last_note,
                move_log=move_log,
            )
            cmd, action = _prompt_human_move(
                board, player, current_name, opponent_key, agent, theme
            )
            if cmd == "toggle_q":
                show_q = not show_q
                last_note = f"Q-value panel {'enabled' if show_q else 'hidden'}."
                continue
            if cmd in ("menu", "quit"):
                return cmd, show_q
            assert action is not None
            r, c = divmod(action, 3)
            move_num += 1
            move_log.append(f"M{move_num}: {mark} -> {action} (r{r},c{c})")
            last_note = f"{current_name} ({mark}) played cell {action}."
        else:
            clear_screen(do_clear)
            render_banner(theme, len(agent.q_table))
            render_scoreboard(name_x, name_o, stats, theme)
            render_board_view(
                board=board,
                last_action=last_action,
                win_line=(),
                theme=theme,
                player_to_move=player,
                agent=agent,
                show_q=show_q,
                header=f"Match: {name_x} (X) vs {name_o} (O)  |  Move {move_num + 1}",
                note=theme.dim(f"{current_name} ({mark}) is thinking..."),
                move_log=move_log,
            )
            if delay > 0:
                time.sleep(delay)
            assert ai_policy is not None
            action = ai_policy(board, player, rng)
            q_info = describe_q_choice(agent, board, player, action) if opponent_key == "q" else None
            r, c = divmod(action, 3)
            move_num += 1
            move_log.append(f"M{move_num}: {mark} -> {action} (r{r},c{c})")
            last_note = f"{current_name} ({mark}) played cell {action}."
            if q_info:
                last_note += f"  [{q_info}]"

        board, _, _, _ = env.step(action)
        last_action = action

    winner = env.winner if env.winner is not None else 0
    win_line = find_win_line(board)
    _record_result(stats, winner, name_x, name_o)

    if winner == PLAYER_X:
        outcome_msg = theme.green(f"WINNER: {name_x} (X)!")
    elif winner == PLAYER_O:
        outcome_msg = theme.green(f"WINNER: {name_o} (O)!")
    else:
        outcome_msg = theme.yellow("RESULT: Game ended in a Draw!")

    clear_screen(do_clear)
    render_banner(theme, len(agent.q_table))
    render_scoreboard(name_x, name_o, stats, theme)
    render_board_view(
        board=board,
        last_action=last_action,
        win_line=win_line,
        theme=theme,
        player_to_move=PLAYER_X,
        agent=agent,
        show_q=False,
        header=f"Final Board: {name_x} (X) vs {name_o} (O)  |  {move_num} moves",
        note=outcome_msg,
        move_log=move_log,
    )
    return "done", show_q


def play_demo_match(
    key_x: str,
    key_o: str,
    agent: QLearningAgent,
    rng: random.Random,
    theme: Theme,
    show_q: bool,
    delay: float,
    do_clear: bool,
) -> None:
    env = TicTacToeEnv()
    board = env.reset()
    px = make_policy(key_x, agent)
    po = make_policy(key_o, agent)
    name_x = OPPONENT_LABELS[key_x]
    name_o = OPPONENT_LABELS[key_o]
    last_action: Optional[int] = None
    last_note = "Starting automated demonstration match..."
    move_log: List[str] = []
    move_num = 0

    while not env.done:
        clear_screen(do_clear)
        render_banner(theme, len(agent.q_table))
        player = env.current_player
        active_key = key_x if player == PLAYER_X else key_o
        active_name = name_x if player == PLAYER_X else name_o
        mark = "X" if player == PLAYER_X else "O"

        render_board_view(
            board=board,
            last_action=last_action,
            win_line=(),
            theme=theme,
            player_to_move=player,
            agent=agent,
            show_q=(show_q and active_key == "q"),
            header=f"Demo Match: {name_x} (X) vs {name_o} (O)  |  Move {move_num + 1}",
            note=last_note,
            move_log=move_log,
        )
        if delay > 0:
            time.sleep(delay)

        action = (px if player == PLAYER_X else po)(board, player, rng)
        q_info = describe_q_choice(agent, board, player, action) if active_key == "q" else None
        r, c = divmod(action, 3)
        move_num += 1
        move_log.append(f"M{move_num}: {mark} -> {action} (r{r},c{c})")
        last_note = f"Move {move_num}: {active_name} ({mark}) played cell {action}."
        if q_info:
            last_note += f"  [{q_info}]"
        board, _, _, _ = env.step(action)
        last_action = action

    winner = env.winner if env.winner is not None else 0
    win_line = find_win_line(board)
    if winner == PLAYER_X:
        outcome = theme.green(f"OUTCOME: {name_x} (X) Wins!")
    elif winner == PLAYER_O:
        outcome = theme.green(f"OUTCOME: {name_o} (O) Wins!")
    else:
        outcome = theme.yellow("OUTCOME: Draw!")

    clear_screen(do_clear)
    render_banner(theme, len(agent.q_table))
    render_board_view(
        board=board,
        last_action=last_action,
        win_line=win_line,
        theme=theme,
        player_to_move=PLAYER_X,
        agent=agent,
        show_q=False,
        header=f"Demo Finished: {name_x} (X) vs {name_o} (O)  |  {move_num} moves",
        note=outcome,
        move_log=move_log,
    )


# ---------------------------------------------------------------------------
# Menus
# ---------------------------------------------------------------------------


def _ask_choice(prompt: str, valid: Sequence[str], default: Optional[str] = None) -> str:
    valid_l = {v.lower() for v in valid}
    while True:
        raw = input(prompt).strip().lower()
        if not raw and default is not None:
            return default
        if raw in valid_l:
            return raw
        print(f"  Invalid choice '{raw}'. Expected one of: {', '.join(valid)}.")


def _choose_side(rng: random.Random, theme: Theme) -> int:
    c = _ask_choice(
        f"  Choose your side [{theme.cyan('X')} = first, {theme.red('O')} = second, R = random] (default X): ",
        ("x", "o", "r"),
        default="x",
    )
    if c == "x":
        return PLAYER_X
    if c == "o":
        return PLAYER_O
    return rng.choice((PLAYER_X, PLAYER_O))


def _choose_ai(label: str, default: str) -> str:
    print(f"  Select {label}: [1] Q-Learning  [2] Tactical  [3] Minimax  [4] Random")
    mapping = {"1": "q", "2": "tactical", "3": "minimax", "4": "random"}
    rev = {v: k for k, v in mapping.items()}
    choice = _ask_choice(f"  Choice (default {rev[default]}): ", ("1", "2", "3", "4"), default=rev[default])
    return mapping[choice]


def interactive_loop(
    agent: QLearningAgent,
    results: Optional[dict],
    rng: random.Random,
    theme: Theme,
    show_q: bool,
    delay: float,
    do_clear: bool,
) -> None:
    session_stats: Dict[str, Dict[str, int]] = {}

    def get_stats(key: str) -> Dict[str, int]:
        if key not in session_stats:
            session_stats[key] = {"x": 0, "o": 0, "draw": 0, "streak": 0, "streak_who": ""}
        return session_stats[key]

    while True:
        clear_screen(do_clear)
        render_banner(theme, len(agent.q_table))
        print()
        print(theme.bold("  Select Mode:"))
        print(f"    [{theme.cyan('1')}] Play vs Q-Learning Agent   {theme.dim('(trained, 4,491 states)')}")
        print(f"    [{theme.cyan('2')}] Play vs Tactical Heuristic   {theme.dim('(1-ply win/block)')}")
        print(f"    [{theme.cyan('3')}] Play vs Minimax Solver       {theme.dim('(optimal / unbeatable)')}")
        print(f"    [{theme.cyan('4')}] Play vs Random Bot           {theme.dim('(easy warmup)')}")
        print(f"    [{theme.cyan('5')}] Local 2-Player (Human vs Human)")
        print(f"    [{theme.cyan('6')}] Watch AI vs AI Demo Match")
        print(f"    [{theme.cyan('7')}] View Evaluation & Ablation Report")
        print(f"    [{theme.cyan('V')}] Toggle Q-Value Panel         (currently {'ON' if show_q else 'OFF'})")
        print(f"    [{theme.cyan('Q')}] Quit")
        print()

        choice = _ask_choice("  Enter selection: ", ("1", "2", "3", "4", "5", "6", "7", "v", "q"))
        if choice == "q":
            print(theme.dim("\n  Thanks for playing! Goodbye.\n"))
            return
        if choice == "v":
            show_q = not show_q
            continue
        if choice == "7":
            clear_screen(do_clear)
            render_banner(theme, len(agent.q_table))
            render_eval_summary(results, theme)
            input(theme.dim("  Press Enter to return to menu... "))
            continue
        if choice == "6":
            print()
            kx = _choose_ai("Player X", "q")
            ko = _choose_ai("Player O", "minimax")
            play_demo_match(kx, ko, agent, rng, theme, show_q, delay, do_clear)
            input(theme.dim("  Press Enter to return to menu... "))
            continue

        mode_map = {"1": "q", "2": "tactical", "3": "minimax", "4": "random", "5": "pvp"}
        opp_key = mode_map[choice]
        human_side = PLAYER_X if opp_key == "pvp" else _choose_side(rng, theme)
        stats = get_stats(f"{opp_key}:{human_side}")

        while True:
            status, show_q = play_match(
                opponent_key=opp_key,
                human_side=human_side,
                agent=agent,
                rng=rng,
                theme=theme,
                show_q=show_q,
                delay=delay,
                do_clear=do_clear,
                stats=stats,
            )
            if status == "quit":
                print(theme.dim("\n  Thanks for playing! Goodbye.\n"))
                return
            if status == "menu":
                break

            again = _ask_choice(
                "  Play again? [Y] rematch, [S] switch sides, [M] menu, [Q] quit (default Y): ",
                ("y", "s", "m", "q"),
                default="y",
            )
            if again == "q":
                print(theme.dim("\n  Thanks for playing! Goodbye.\n"))
                return
            if again == "m":
                break
            if again == "s" and opp_key != "pvp":
                human_side = -human_side
                stats = get_stats(f"{opp_key}:{human_side}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play Tic-Tac-Toe in the terminal against the trained Q-Learning agent."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_DIR / "outputs" / "q_table.pkl",
        help="Path to the trained Q-table pickle file.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=PROJECT_DIR / "outputs" / "results.json",
        help="Path to the evaluation results JSON file.",
    )
    parser.add_argument(
        "--mode",
        choices=("menu", "q", "tactical", "minimax", "random", "pvp", "demo", "report"),
        default="menu",
        help="Start directly in a specific mode (default: interactive menu).",
    )
    parser.add_argument(
        "--side",
        choices=("x", "o", "random"),
        default="x",
        help="Your mark when launching directly into a match (default: x).",
    )
    parser.add_argument(
        "--demo-x",
        choices=("q", "tactical", "minimax", "random"),
        default="q",
        help="Player X policy for --mode demo (default: q).",
    )
    parser.add_argument(
        "--demo-o",
        choices=("q", "tactical", "minimax", "random"),
        default="minimax",
        help="Player O policy for --mode demo (default: minimax).",
    )
    parser.add_argument(
        "--show-q",
        action="store_true",
        help="Show the learned Q-values panel beside the board.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.55,
        help="Delay in seconds for AI moves / demo animation (default: 0.55).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible AI tie-breaking / random bot.",
    )
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    parser.add_argument("--ascii", action="store_true", help="Use plain ASCII board borders.")
    parser.add_argument("--no-clear", action="store_true", help="Do not clear terminal between moves.")
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="Exit with an error instead of auto-training if q_table.pkl is missing.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    ansi_ok = (not args.no_color) and sys.stdout.isatty() and _enable_windows_ansi()
    unicode_ok = (not args.ascii) and _supports_utf8()
    theme = Theme(enabled=ansi_ok, unicode_box=unicode_ok)
    rng = random.Random(args.seed)
    do_clear = not args.no_clear

    try:
        agent, results = load_agent(
            args.model, args.results, theme, allow_train=not args.no_train
        )

        if args.mode == "report":
            render_banner(theme, len(agent.q_table))
            render_eval_summary(results, theme)
            return 0

        if args.mode == "demo":
            play_demo_match(
                args.demo_x, args.demo_o, agent, rng, theme, args.show_q, max(0.0, args.delay), do_clear
            )
            return 0

        if args.mode == "menu":
            interactive_loop(agent, results, rng, theme, args.show_q, max(0.0, args.delay), do_clear)
            return 0

        human_side = (
            PLAYER_X if args.side == "x"
            else PLAYER_O if args.side == "o"
            else rng.choice((PLAYER_X, PLAYER_O))
        )
        stats = {"x": 0, "o": 0, "draw": 0, "streak": 0, "streak_who": ""}
        show_q = args.show_q
        while True:
            status, show_q = play_match(
                opponent_key=args.mode,
                human_side=human_side,
                agent=agent,
                rng=rng,
                theme=theme,
                show_q=show_q,
                delay=max(0.0, args.delay),
                do_clear=do_clear,
                stats=stats,
            )
            if status != "done":
                break
            again = _ask_choice(
                "  Play again? [Y] rematch, [S] switch sides, [Q] quit (default Y): ",
                ("y", "s", "q"),
                default="y",
            )
            if again == "q":
                break
            if again == "s" and args.mode != "pvp":
                human_side = -human_side
        return 0
    except (KeyboardInterrupt, EOFError):
        print("\n\n  Exited game. Goodbye!\n")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
