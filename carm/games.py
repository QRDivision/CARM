"""Repeated zero-sum games.

Every matrix in this module is either a standard game with a known value or is
generated deterministically from an explicit seed, so the package needs no data
files. All arrays are indexed as ``matrix[defender_action, opponent_action]``.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np

__all__ = ["Game", "standard_games", "random_game", "solve_equilibrium"]


@dataclass(frozen=True)
class Game:
    """A repeated zero-sum game in normal form.

    Attributes
    ----------
    name:
        Identifier used in reports and file names.
    matrix:
        Payoff matrix ``A`` with shape ``(N_a, N_b)``.
    equilibrium:
        Minimax (security) strategy of the defender, shape ``(N_a,)``.
    value:
        Value of the game ``v = max_pi min_b pi^T A e_b``.
    """

    name: str
    matrix: np.ndarray
    equilibrium: np.ndarray
    value: float

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=float)
        equilibrium = np.asarray(self.equilibrium, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("matrix must be two-dimensional")
        if equilibrium.shape != (matrix.shape[0],):
            raise ValueError("equilibrium must have one entry per defender action")
        if not np.isclose(equilibrium.sum(), 1.0):
            raise ValueError("equilibrium must sum to one")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "equilibrium", equilibrium)

    @property
    def centered(self) -> np.ndarray:
        """Payoff matrix shifted by the value of the game."""
        return self.matrix - self.value

    @property
    def actions(self) -> int:
        return self.matrix.shape[0]

    @property
    def observations(self) -> int:
        return self.matrix.shape[1]


def solve_equilibrium(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the minimax strategy of the defender and the value of the game.

    The linear program is

        maximise  v
        subject to  A^T pi >= v * 1,  sum(pi) = 1,  pi >= 0.

    Only asymmetric games need this solver; the standard games ship with a known
    uniform security strategy, so scipy is imported lazily.
    """
    try:
        from scipy.optimize import linprog
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "solve_equilibrium requires scipy; install it with `pip install scipy`"
        ) from exc

    matrix = np.asarray(matrix, dtype=float)
    rows, columns = matrix.shape
    result = linprog(
        np.r_[np.zeros(rows), -1.0],
        A_ub=np.c_[-matrix.T, np.ones(columns)],
        b_ub=np.zeros(columns),
        A_eq=np.r_[np.ones(rows), 0.0][None, :],
        b_eq=[1.0],
        bounds=[(0.0, None)] * rows + [(None, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"minimax program failed: {result.message}")
    return result.x[:-1], float(result.x[-1])


def _uniform_equilibrium_game(name: str, matrix: np.ndarray) -> Game:
    """Symmetric standard game: value zero, uniform security strategy."""
    rows = matrix.shape[0]
    return Game(name, matrix, np.full(rows, 1.0 / rows), 0.0)


def standard_games() -> Dict[str, Game]:
    """The symmetric standard games used in the paper."""
    matching_pennies = np.array([[1.0, -1.0], [-1.0, 1.0]])
    rock_paper_scissors = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
    cyclic5 = np.array(
        [[0 if i == j else (1 if (i - j) % 5 in (1, 2) else -1) for j in range(5)] for i in range(5)],
        dtype=float,
    )
    offsets = (np.arange(5)[:, None] - np.arange(5)) % 5
    cyclic5_weighted = np.array([0.0, 1.0, 0.3, -0.3, -1.0])[offsets]
    return {
        "MatchingPennies": _uniform_equilibrium_game("MatchingPennies", matching_pennies),
        "RPS": _uniform_equilibrium_game("RPS", rock_paper_scissors),
        "RPS_half": _uniform_equilibrium_game("RPS_half", 0.5 * rock_paper_scissors),
        "Cyclic5": _uniform_equilibrium_game("Cyclic5", cyclic5),
        "Cyclic5_weighted": _uniform_equilibrium_game("Cyclic5_weighted", cyclic5_weighted),
    }


def random_game(rows: int, columns: int, seed: int, shift: float = 0.2) -> Game:
    """Asymmetric game drawn independently of any evaluated outcome.

    A fixed shift is applied so that the game has a non-trivial value and a
    non-uniform security strategy, which is what makes the asymmetric suite a
    test of risk control rather than of a single pure action.
    """
    matrix = np.random.default_rng(seed).uniform(-0.8, 0.8, (rows, columns)) + shift
    equilibrium, value = solve_equilibrium(matrix)
    if abs(value) < 1e-4 or np.allclose(equilibrium, 1.0 / rows):
        raise ValueError(f"Random{rows}x{columns}: matrix fails the predeclared conditions")
    return Game(f"Random{rows}x{columns}", matrix, equilibrium, value)
