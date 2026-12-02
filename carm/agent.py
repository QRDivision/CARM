"""CARM: Context-Audited Risk-limited Mixture.

The agent keeps ten candidate responses to the current opponent distribution,
weights them with full-information reward feedback, and deploys the mixture
behind a cumulative-credit gate. The gate exposes the mixture only up to the
risk that the credit accumulated so far can pay for, which keeps the realised
cumulative conditional reward above ``-epsilon * t`` at every prefix.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

from .games import Game
from .opponents import HORIZON, draw
from .predictor import NeuralPredictor, softmax

__all__ = ["CARMConfig", "Trajectory", "CARM", "expert_names"]

EXPERT_NAMES = (
    "Equilibrium",
    "Neural",
    "Empirical4",
    "Empirical16",
    "Empirical64",
    "EmpiricalAll",
    "Transition",
    "Hedge008",
    "Hedge023",
    "Hedge070",
)
"""Order of the ten candidate responses inside the mixture."""


def expert_names() -> Sequence[str]:
    """Names of the ten candidate responses, in mixture order."""
    return EXPERT_NAMES


@dataclass
class CARMConfig:
    """Hyperparameters of CARM.

    The defaults are the values locked for the paper. ``audit_window`` and
    ``audit_threshold`` control the temporal-disagreement audit; ``beta`` is the
    payoff-softmax temperature; ``eta`` and ``share`` are the learning rate and
    the fixed-share mixing weight of the full-information reward update;
    ``epsilon`` is the cumulative risk allowance.
    """

    beta: float = 0.03
    eta: float = 2.0
    share: float = 0.02
    audit_window: int = 4
    audit_threshold: float = 0.2
    epsilon: float = 0.05
    horizon: int = HORIZON
    long_window: int = 64
    expert_stages: tuple = (0.08, 0.23, 0.70)

    def __post_init__(self) -> None:
        if self.audit_window < 1 or self.long_window < 1:
            raise ValueError("window lengths must be positive")
        if not 0.0 <= self.share < 1.0:
            raise ValueError("share must lie in [0, 1)")
        if self.beta <= 0:
            raise ValueError("beta must be positive")
        if len(self.expert_stages) != 3:
            raise ValueError("expert_stages must contain three payoff temperatures")
        self.expert_stages = tuple(float(x) for x in self.expert_stages)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "CARMConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload.pop("$schema", None)
        return cls(**payload)

    def to_json(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")

    def as_dict(self) -> Dict:
        payload = asdict(self)
        payload["expert_stages"] = list(payload["expert_stages"])
        return payload


@dataclass
class Trajectory:
    """Per-episode metrics and the traces behind them."""

    reward: np.ndarray
    """Realised mean payoff per episode, shape ``(episodes,)``."""
    risk: np.ndarray
    """Largest instantaneous exposure to loss per episode."""
    prefix: np.ndarray
    """Minimum prefix-mean realised payoff per episode."""
    gate: np.ndarray
    """Fraction of rounds in which the gate reduced the exposure."""
    audit: np.ndarray
    """Fraction of rounds in which the short context was selected."""
    reward_trace: np.ndarray
    audit_trace: np.ndarray
    weights: np.ndarray
    """Mixture weights per round, shape ``(episodes, horizon, 10)``."""
    exposures: np.ndarray
    """Exposure ``lambda_t`` applied to the mixture."""
    uncertainty: np.ndarray
    """Normalised entropy of the long-context prediction."""
    policies: np.ndarray
    """Deployed policy per round, shape ``(episodes, horizon, defender actions)``."""
    history: np.ndarray

    def summary(self) -> Dict[str, float]:
        return {
            "reward": float(self.reward.mean()),
            "risk": float(self.risk.max()),
            "prefix": float(self.prefix.min()),
            "gate": float(self.gate.mean()),
            "audit": float(self.audit.mean()),
        }


def cumulative_exposure(candidate: np.ndarray, game: Game, credit: np.ndarray,
                        t: int, epsilon: float):
    """Split a proposal into exposure and security strategy.

    Returns the deployed policy, the per-episode exposure ``lambda_t`` and the
    instantaneous risk ``rho_t`` of the proposal. The budget is the accumulated
    credit plus the allowance earned so far, ``B_t = R_{t-1} + epsilon * (t+1)``,
    so the gate opens only as far as past returns have paid for.
    """
    risk = np.maximum(0.0, -(candidate @ game.centered).min(axis=1))
    budget = np.maximum(0.0, credit + epsilon * (t + 1))
    fraction = np.minimum(1.0, budget / np.maximum(risk, 1e-100))
    fraction[risk <= 1e-12] = 1.0
    played = game.equilibrium + fraction[:, None] * (candidate - game.equilibrium)
    return played, fraction, risk


class CARM:
    """Context-audited, risk-limited mixture over ten candidate responses."""

    def __init__(self, config: Optional[CARMConfig] = None,
                 predictor: Optional[NeuralPredictor] = None) -> None:
        self.config = config or CARMConfig()
        self.predictor = predictor
        self.training: Optional[Dict] = None

    # ------------------------------------------------------------------ helpers
    def _require_predictor(self, game: Game) -> NeuralPredictor:
        if self.predictor is None:
            self.predictor = NeuralPredictor(game.observations, seed=0)
            self.training = self.predictor.train(seed=0)
        return self.predictor

    def candidates(self, game: Game, counts, transitions, previous, neural, t):
        """Assemble the ten candidate responses for the current round.

        Returns an array of shape ``(episodes, 10, defender actions)``.
        """
        cfg = self.config
        columns, rows = game.observations, game.actions
        centered = game.centered

        def smoothed(window: int):
            return (counts[window] + 0.4) / (min(t, window) + 0.4 * columns)

        transition_counts = transitions[np.arange(len(previous)), previous] + 0.4
        empirical = [smoothed(w) for w in (4, 16, 64, cfg.horizon)]
        transition = transition_counts / transition_counts.sum(1, keepdims=True)

        forecasts = np.stack([neural, *empirical, transition], axis=1)
        responses = softmax((forecasts @ centered.T) / cfg.beta)
        scores = counts[cfg.horizon] @ centered.T
        payoff_responses = softmax(
            scores[:, None] * np.asarray(cfg.expert_stages, dtype=float)[None, :, None]
        )
        return np.concatenate(
            (np.broadcast_to(game.equilibrium, (len(previous), 1, rows)), responses, payoff_responses),
            axis=1,
        )

    # ------------------------------------------------------------------ rollout
    def run(
        self,
        game: Game,
        inputs: np.ndarray,
        opponent: str = "fixed",
        horizon: Optional[int] = None,
    ) -> Trajectory:
        """Play ``inputs.shape[0]`` episodes of length ``horizon`` against a game.

        Parameters
        ----------
        game:
            The repeated zero-sum game.
        inputs:
            For ``opponent='fixed'`` these are the opponent actions to replay;
            for ``opponent='greedy'`` they are the uniforms used to sample among
            payoff-minimising actions; for the learning opponents they are the
            uniforms used to sample the learning policy.
        opponent:
            ``'fixed'``, ``'greedy'``, ``'learningH'`` or ``'learningFP'``.
        """
        cfg = self.config
        predictor = self._require_predictor(game)
        horizon = horizon or cfg.horizon
        if opponent == "fixed":
            inputs = np.asarray(inputs, dtype=int)
        else:
            inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim != 2:
            raise ValueError("inputs must have shape (episodes, horizon)")
        count, length = inputs.shape
        if length < horizon:
            raise ValueError("inputs are shorter than the horizon")

        matrix = game.centered
        rows, columns = matrix.shape
        index = np.arange(count)
        eye = np.eye(columns)

        history = np.empty((count, horizon), dtype=np.int16)
        reward = np.empty((count, horizon))
        risks = np.empty_like(reward)
        exposures = np.ones_like(reward)
        audit = np.zeros_like(reward)
        credit = np.zeros(count)
        opponent_gains = np.zeros((count, columns))

        windows = {4, 8, 16, cfg.long_window, cfg.horizon, cfg.audit_window}
        counts = {w: np.zeros((count, columns)) for w in windows}
        transitions = np.zeros((count, columns, columns))
        weights = np.full((count, len(EXPERT_NAMES)), 1.0 / len(EXPERT_NAMES))

        weight_trace, audit_trace, policy_trace, uncertainty = [], [], [], []

        for t in range(horizon):
            short = predictor.predict(counts[cfg.audit_window], min(t, cfg.audit_window))
            long = predictor.predict(counts[cfg.long_window], min(t, cfg.long_window))
            distance = 0.5 * np.abs(short - long).sum(1)
            flag = (distance > cfg.audit_threshold) & (t >= cfg.audit_window)
            neural = np.where(flag[:, None], short, long)
            previous = history[:, t - 1] if t else np.zeros(count, dtype=int)

            experts = self.candidates(game, counts, transitions, previous, neural, t)
            candidate = np.einsum("bi,bia->ba", weights, experts)
            weight_trace.append(weights.copy())

            played, fraction, _ = cumulative_exposure(candidate, game, credit, t, cfg.epsilon)
            exposures[:, t] = fraction
            audit[:, t] = flag

            payoffs = played @ matrix
            action = self._opponent_action(opponent, payoffs, inputs[:, t], opponent_gains, t)
            history[:, t] = action
            reward[:, t] = payoffs[index, action]
            risks[:, t] = np.maximum(0.0, -payoffs.min(1))
            credit += reward[:, t]

            gains = np.einsum("bia,ba->bi", experts, matrix[:, action].T)
            weights = ((1 - cfg.share) * softmax(np.log(weights.clip(1e-100)) + cfg.eta * gains)
                       + cfg.share / len(EXPERT_NAMES))

            if t:
                transitions *= 0.95
                transitions[index, previous, action] += 1
            for window in counts:
                counts[window] += eye[action]
                if t >= window:
                    counts[window] -= eye[history[:, t - window]]

            audit_trace.append(flag.astype(float))
            policy_trace.append(played)
            uncertainty.append(-(long * np.log(long.clip(1e-12))).sum(1) / np.log(columns))

        prefix = reward.cumsum(1) / np.arange(1, horizon + 1)
        if prefix.min() < -cfg.epsilon - 2e-9:
            raise ArithmeticError("cumulative-credit gate violated the prefix floor")

        return Trajectory(
            reward=reward.mean(1),
            risk=risks.max(1),
            prefix=prefix.min(1),
            gate=(exposures < 1 - 1e-10).mean(1),
            audit=audit.mean(1),
            reward_trace=reward,
            audit_trace=np.stack(audit_trace, axis=1),
            weights=np.stack(weight_trace, axis=1),
            exposures=exposures,
            uncertainty=np.stack(uncertainty, axis=1),
            policies=np.stack(policy_trace, axis=1),
            history=history,
        )

    @staticmethod
    def _opponent_action(opponent, payoffs, inputs, gains, t):
        """Sample the opponent action, or replay the given sequence."""
        if opponent == "fixed":
            return inputs
        if opponent == "greedy":
            ties = payoffs <= payoffs.min(1, keepdims=True) + 1e-12
            return draw(ties / ties.sum(1, keepdims=True), inputs)
        if opponent == "learningH":
            probability = softmax(0.25 * gains)
        elif opponent == "learningFP":
            probability = softmax(12 * gains / max(1, t))
        else:
            raise ValueError(f"unknown opponent: {opponent}")
        action = draw(probability, inputs)
        gains -= payoffs
        return action
