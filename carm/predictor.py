"""Frozen neural opponent predictor.

The predictor maps a normalised action-count vector and a window-length feature
to a distribution over opponent actions. It is trained offline on synthetic
Dirichlet--multinomial samples and is never updated during an episode, which is
what makes the audited response deployable without online retraining.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

__all__ = ["NeuralPredictor", "softmax"]


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.exp(x - x.max(axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


class NeuralPredictor:
    """One-hidden-layer tanh network followed by a softmax output layer.

    Parameters
    ----------
    actions:
        Number of opponent actions ``N_b``.
    seed:
        Seed for the initial weights.
    hidden:
        Number of hidden units (32 in the paper).
    """

    def __init__(self, actions: int, seed: int, hidden: int = 32) -> None:
        self.actions = int(actions)
        self.hidden = int(hidden)
        rng = np.random.default_rng(seed)
        self.params = [
            rng.normal(0.0, 0.25, (self.actions + 1, self.hidden)),
            np.zeros(self.hidden),
            rng.normal(0.0, 0.15, (self.hidden, self.actions)),
            np.zeros(self.actions),
        ]

    # ------------------------------------------------------------------ forward
    def forward(self, features: np.ndarray) -> np.ndarray:
        weights, bias, output, offset = self.params
        return softmax(np.tanh(features @ weights + bias) @ output + offset)

    def features(self, counts: np.ndarray, window: np.ndarray) -> np.ndarray:
        """Normalised counts plus ``log(1+n)/log(65)`` as the length feature."""
        window = np.asarray(window, dtype=float)[:, None]
        return np.column_stack((counts / window, np.log1p(window[:, 0]) / np.log(65.0)))

    def predict(self, counts: np.ndarray, window) -> np.ndarray:
        """Predict the opponent distribution from a count vector.

        ``window`` is the number of actions actually observed; an empty history
        returns the uniform distribution.
        """
        counts = np.atleast_2d(counts)
        window = np.broadcast_to(np.asarray(window, dtype=float), (len(counts),))
        result = np.full_like(counts, 1.0 / self.actions, dtype=float)
        filled = window > 0
        if filled.any():
            result[filled] = self.forward(self.features(counts[filled], window[filled]))
        return result

    # ------------------------------------------------------------------ training
    def train(
        self,
        seed: int,
        steps: int = 500,
        examples: int = 12000,
        batch: int = 256,
        learning_rate: float = 3e-3,
        concentration: float = 0.4,
        max_window: int = 64,
    ) -> Dict[str, float]:
        """Train on synthetic Dirichlet--multinomial samples.

        Latent opponent distributions are drawn from ``Dirichlet(0.4 * 1)``,
        window lengths from ``Uniform{1, ..., 64}``, and counts from the
        corresponding multinomial. Cross-entropy to the latent distribution is
        minimised with Adam. Returns held-out calibration diagnostics.
        """
        rng = np.random.default_rng(seed)
        latent = rng.dirichlet(np.full(self.actions, concentration), size=examples)
        lengths = rng.integers(1, max_window + 1, size=examples)
        counts = np.array([rng.multinomial(int(n), q) for n, q in zip(lengths, latent)])
        features = np.column_stack((counts / lengths[:, None], np.log1p(lengths) / np.log(65.0)))

        first = [np.zeros_like(p) for p in self.params]
        second = [p.copy() for p in first]
        loss_trace = []
        for step in range(1, steps + 1):
            index = rng.integers(0, examples, batch)
            x, target = features[index], latent[index]
            weights, bias, output, offset = self.params
            hidden = np.tanh(x @ weights + bias)
            predicted = softmax(hidden @ output + offset)
            delta = (predicted - target) / len(index)
            hidden_grad = (delta @ output.T) * (1.0 - hidden * hidden)
            grads = [x.T @ hidden_grad, hidden_grad.sum(0), hidden.T @ delta, delta.sum(0)]
            for j, grad in enumerate(grads):
                first[j] = 0.9 * first[j] + 0.1 * grad
                second[j] = 0.999 * second[j] + 0.001 * grad * grad
                m_hat = first[j] / (1 - 0.9**step)
                v_hat = second[j] / (1 - 0.999**step)
                self.params[j] -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
            if step % 50 == 0:
                loss_trace.append(
                    [step, float(-(target * np.log(predicted + 1e-12)).sum(1).mean())]
                )

        # Stationary calibration on held-out synthetic data.
        check_latent = rng.dirichlet(np.full(self.actions, concentration), size=2000)
        check_lengths = rng.integers(1, max_window + 1, size=2000)
        check_counts = np.array(
            [rng.multinomial(int(n), q) for n, q in zip(check_lengths, check_latent)]
        )
        predicted = self.forward(
            np.column_stack((check_counts / check_lengths[:, None],
                             np.log1p(check_lengths) / np.log(65.0)))
        )
        return {
            "loss_trace": loss_trace,
            "heldout_brier": float(((predicted - check_latent) ** 2).sum(1).mean()),
            "examples": examples,
            "steps": steps,
        }

    # ------------------------------------------------------------------ io
    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            actions=self.actions,
            hidden=self.hidden,
            **{f"param_{i}": p for i, p in enumerate(self.params)},
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "NeuralPredictor":
        with np.load(path) as archive:
            model = cls(int(archive["actions"]), seed=0, hidden=int(archive["hidden"]))
            model.params = [archive[f"param_{i}"] for i in range(4)]
        return model

    def describe(self) -> str:
        return json.dumps(
            {"actions": self.actions, "hidden": self.hidden,
             "parameters": int(sum(p.size for p in self.params))},
            indent=2,
        )
