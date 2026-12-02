"""Opponent processes and action sampling.

The generators below produce the action sequences over which CARM is evaluated:
stationary, switching, drifting, cyclic, spiking, abrupt-switch, and two
learning opponents. Each generator is a pure function of a seeded generator, so
a reported episode can be regenerated exactly.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "HORIZON",
    "CONDITIONS",
    "EpisodeBatch",
    "rng",
    "draw",
    "episodes",
]

HORIZON = 128
"""Interaction horizon used in the paper, in rounds."""

CONDITIONS = (
    "stationary",
    "switch",
    "fast4",
    "drift",
    "cycle",
    "spike",
    "abrupt2",
    "abrupt4",
    "abrupt8",
    "abrupt16",
    "learningH",
    "learningFP",
)

_DWELL = {"stationary": HORIZON, "switch": 16, "fast4": 4}


@dataclass
class EpisodeBatch:
    """Opponent actions and the latent structure that produced them."""

    actions: np.ndarray
    """Chosen opponent actions, shape ``(episodes, horizon)``."""
    truth: Optional[np.ndarray]
    """Latent opponent distribution per round, or ``None`` for learning opponents."""
    lag: np.ndarray
    """Rounds since the most recent change, ``-1`` when not applicable."""
    jump: np.ndarray
    """Total-variation size of the most recent change, per round."""


def rng(*seeds: int) -> np.random.Generator:
    """Deterministic generator built from a seed sequence."""
    return np.random.default_rng(np.random.SeedSequence(seeds))


def draw(probabilities: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Inverse-transform sampling along the last axis."""
    return np.minimum(
        (uniforms[..., None] >= probabilities.cumsum(axis=-1)).sum(-1),
        probabilities.shape[-1] - 1,
    )


def episodes(
    columns: int,
    condition: str,
    count: int,
    generator: np.random.Generator,
    horizon: int = HORIZON,
) -> EpisodeBatch:
    """Sample a batch of opponent episodes for one condition."""
    times = np.arange(horizon)
    uniforms = generator.random((count, horizon))
    lag = np.full(horizon, -1)
    jump = np.zeros((count, horizon))

    if condition.startswith("learning"):
        return EpisodeBatch(uniforms, None, lag, jump)

    if condition == "cycle":
        actions = (times + generator.integers(columns, size=(count, 1))) % columns
        truth = np.eye(columns)[actions]
        return EpisodeBatch(draw(truth, uniforms), truth, lag, jump)

    if condition == "drift":
        start, end = generator.dirichlet(np.full(columns, 0.4), size=(2, count))
        fraction = times[None, :, None] / (horizon - 1)
        truth = start[:, None] * (1 - fraction) + end[:, None] * fraction
        return EpisodeBatch(draw(truth, uniforms), truth, lag, jump)

    if condition == "spike" or condition.startswith("abrupt"):
        dwell = horizon if condition == "spike" else int(condition[len("abrupt"):])
        first = generator.integers(columns, size=(count, 1))
        second = (first + generator.integers(1, columns, size=(count, 1))) % columns
        leaders = np.where((times // dwell) % 2 == 0, first, second)
        strength = generator.uniform(0.65, 0.95, size=(count, 1, 1))
        truth = strength * np.eye(columns)[leaders] + (1 - strength) / columns
        if condition.startswith("abrupt"):
            lag = np.where(times >= dwell, times % dwell, -1)
            change = 0.5 * np.abs(truth[:, dwell::dwell] - truth[:, : horizon - dwell:dwell]).sum(2)
            jump[:, dwell:] = np.repeat(change, dwell, axis=1)
        return EpisodeBatch(draw(truth, uniforms), truth, lag, jump)

    dwell = _DWELL[condition]
    truth = generator.dirichlet(np.full(columns, 0.4), size=(count, horizon // dwell))
    truth = np.repeat(truth, dwell, axis=1)
    if condition in ("switch", "fast4"):
        lag = np.where(times >= dwell, times % dwell, -1)
        change = 0.5 * np.abs(truth[:, dwell::dwell] - truth[:, : horizon - dwell:dwell]).sum(2)
        jump[:, dwell:] = np.repeat(change, dwell, axis=1)
    return EpisodeBatch(draw(truth, uniforms), truth, lag, jump)


def make_episodes(
    columns: int,
    condition: str,
    count: int,
    seed: int,
    horizon: int = HORIZON,
    stream: int = 100,
) -> EpisodeBatch:
    """Convenience wrapper: one independent stream per condition."""
    return episodes(columns, condition, count, rng(seed, stream, CONDITIONS.index(condition)), horizon)
