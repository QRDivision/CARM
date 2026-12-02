"""CARM — Context-Audited Risk-limited Mixture.

A reference implementation of the method described in

    CARM: Context-Audited Risk-limited Mixture for Repeated Zero-Sum Games

The package contains the proposed method only. Comparison methods used in the
paper (Hedge, action-level fixed share, safe-vertex / SPS responses, Bayesian
policy reuse and its growing-library variant) are deliberately not included.

Public API
----------
Game, standard_games, random_game, solve_equilibrium
NeuralPredictor
CARMConfig, CARM, Trajectory
"""

from .games import Game, random_game, solve_equilibrium, standard_games
from .agent import CARM, CARMConfig, Trajectory
from .predictor import NeuralPredictor, softmax

__all__ = [
    "Game",
    "standard_games",
    "random_game",
    "solve_equilibrium",
    "NeuralPredictor",
    "softmax",
    "CARMConfig",
    "CARM",
    "Trajectory",
]

__version__ = "1.0.0"
