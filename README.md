# Tic-Tac-Toe Reinforcement Learning (Tabular Q-Learning)

A complete, self-contained Reinforcement Learning solution for 3×3 Tic-Tac-Toe using canonical Tabular Q-Learning with ε-greedy exploration, opponent curriculum training, exact Minimax benchmarking, and automated visualization generation.

## Files

- `tic_tac_toe_rl.py` — Environment (`TicTacToeEnv`), opponents (`random_policy`, `tactical_policy`, exact memoized `minimax_policy`), `QLearningAgent`, training loop, ablation study, evaluation, gameplay demos, and plotting.
- `play_game.py` — Interactive terminal game (Human vs Q-Learning / Tactical / Minimax / Random, local 2-player, animated AI vs AI demo, live Q-value panel, hints, scoreboard, and evaluation report).
- `test_tic_tac_toe_rl.py` — Unit tests covering win/draw detection, invalid-move penalty, canonical perspective symmetry, Minimax optimality, and Bellman update math.
- `outputs/` — Generated plots, trained Q-table (`q_table.pkl`), and exact metrics (`results.json`).

## Requirements

- Python 3.9+
- `numpy`
- `matplotlib`

Install dependencies with:

```bash
pip install -r requirements.txt
```

No `gym`/`gymnasium`, PyTorch, or internet access is required.

## Quick Start

Run the unit tests:

```bash
python -m unittest discover -v
```

Run the interactive terminal game (loads `outputs/q_table.pkl`):

```bash
python play_game.py
```

Direct mode examples:

- `python play_game.py --mode q --side x --show-q` — play against the Q-learning agent with the live Q-value panel
- `python play_game.py --mode minimax --side o` — play second against optimal Minimax
- `python play_game.py --mode demo --demo-x q --demo-o minimax --show-q` — watch an animated AI vs AI match
- `python play_game.py --mode report` — print the saved evaluation & curriculum ablation summary

Train the agent, evaluate against Random / Tactical / Minimax, run the curriculum ablation, print gameplay demos, and generate all figures:

```bash
python tic_tac_toe_rl.py
```

Optional CLI flags:

- `--episodes 80000` — number of training episodes
- `--eval-games 1000` — games per matchup during final evaluation
- `--seed 42` — random seed
- `--out-dir outputs` — output directory
- `--skip-ablation` — skip Random-only vs. Self-Play-only comparison
