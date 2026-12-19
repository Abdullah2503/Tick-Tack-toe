"""Unit tests for the Tic-Tac-Toe RL environment, Minimax solver, and Q-Learning agent."""

import random
import unittest

import numpy as np

from tic_tac_toe_rl import (
    EMPTY,
    PLAYER_O,
    PLAYER_X,
    QLearningAgent,
    TicTacToeEnv,
    canonical_state,
    check_winner,
    minimax_policy,
    play_game,
)


class TestTicTacToeRL(unittest.TestCase):
    def test_win_draw_ongoing_detection(self) -> None:
        self.assertIsNone(check_winner((EMPTY,) * 9))
        self.assertEqual(check_winner((1, 1, 1, -1, -1, 0, 0, 0, 0)), PLAYER_X)
        self.assertEqual(check_winner((1, 0, 1, -1, -1, -1, 1, 0, 0)), PLAYER_O)
        self.assertEqual(check_winner((1, 0, -1, 0, 1, -1, 0, 0, 1)), PLAYER_X)
        self.assertEqual(check_winner((1, -1, 1, 1, -1, -1, -1, 1, 1)), 0)

    def test_env_invalid_action_penalized(self) -> None:
        env = TicTacToeEnv()
        env.step(0)  # X plays 0
        _, reward, done, info = env.step(0)  # O attempts occupied cell 0
        self.assertTrue(done)
        self.assertEqual(reward, env.REWARD_INVALID)
        self.assertEqual(info["invalid"], 1)
        self.assertEqual(env.winner, PLAYER_X)

    def test_canonical_state_flips_perspective(self) -> None:
        board = (1, -1, 0, 0, 1, -1, 0, 0, 0)
        self.assertEqual(canonical_state(board, PLAYER_X), board)
        self.assertEqual(canonical_state(board, PLAYER_O), (-1, 1, 0, 0, -1, 1, 0, 0, 0))

    def test_minimax_vs_minimax_always_draws(self) -> None:
        rng = random.Random(123)
        env = TicTacToeEnv()
        for _ in range(30):
            winner, _ = play_game(env, minimax_policy, minimax_policy, rng)
            self.assertEqual(winner, 0)

    def test_q_update_bellman_math(self) -> None:
        agent = QLearningAgent(alpha=0.5, gamma=0.9)
        s = (1, 1, 0, -1, -1, 0, 0, 0, 0)
        td = agent.update(s, 2, 1.0, None, True)
        self.assertAlmostEqual(td, 1.0)
        self.assertAlmostEqual(agent.get_q_values(s)[2], 0.5)

        s_prev = (1, 0, 0, -1, -1, 0, 0, 0, 0)
        # Next state is s where max legal Q is 0.5 (cell 2)
        agent.update(s_prev, 1, 0.0, s, False)
        expected = 0.5 * (0.0 + 0.9 * 0.5 - 0.0)
        self.assertAlmostEqual(agent.get_q_values(s_prev)[1], expected)


if __name__ == "__main__":
    unittest.main()
