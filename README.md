# CARM — Context-Audited Risk-limited Mixture

Reference implementation of **CARM**, a method for adaptive strategic decision-making in
repeated zero-sum games. CARM decouples *multiscale opponent modelling* from *cumulative
risk allocation*: ten candidate responses to the current opponent distribution are
combined by full-information reward weighting, and the resulting mixture is deployed
through a cumulative-credit gate that keeps the realised cumulative conditional reward
above a prescribed floor at every prefix.

This repository contains the proposed method only. The comparison methods evaluated in
the paper (Hedge, action-level fixed share, safe-vertex / SPS responses, Bayesian policy
reuse and its growing-library variant) and all experimental data are intentionally not
included.

## Method at a glance

| Stage | What it does |
| --- | --- |
| **Candidate responses** | Ten responses are built each round from a frozen neural predictor, four empirical frequency windows (4 / 16 / 64 / all rounds), a decayed first-order transition model with conjugate smoothing, and three cumulative-payoff weighted responses. The minimax strategy is kept as a separate component of the mixture. |
| **Context audit** | The short-window and long-window predictions are compared by total variation distance; the short context is used once the distance exceeds `audit_threshold` and the short window is full. This is a *selection* between two contexts, not a re-fit. |
| **Reward weighting** | Exponential weights with a fixed-share floor are updated from realised rewards. Because the payoff matrix is known and the opponent action is observed after each round, the payoff of *every* candidate against the realised action is available, so no gradient or online neural update is needed. |
| **Cumulative-credit gate** | With `R_{t-1}` the accumulated realised reward, the budget is `B_t = R_{t-1} + epsilon * t`. The proposal is exposed only up to `lambda_t = min(1, B_t / rho_t)`, where `rho_t` is the instantaneous worst-case loss of the proposal; the remainder is allocated to the minimax strategy. |

The deployed policy is therefore `p_t = lambda_t * x_t + (1 - lambda_t) * p0`, and the
gate enforces `min_t (1/t) * sum_{s<=t} p_s^T A e_{b_s} >= -epsilon` by construction.

## Installation

```bash
git clone https://github.com/QRDivision/CARM.git
cd CARM
python -m pip install -r requirements.txt
```

Python 3.9+ and NumPy are required. SciPy is needed only to solve the minimax program of
asymmetric games (`carm.random_game`); the symmetric standard games ship with a known
uniform security strategy, so the main path runs on NumPy alone.

## Quick start

```bash
python scripts/run_demo.py --game RPS --condition switch --episodes 12 --seed 5101
```

This trains a predictor from scratch (a few seconds), replays one batch of switching
opponents, prints the metrics and writes `results/demo/episodes.csv` together with a
resolved copy of the configuration.

Available games: `MatchingPennies`, `RPS`, `RPS_half`, `Cyclic5`, `Cyclic5_weighted`, or
`Random<rows>x<columns>` for an asymmetric game. Available opponent processes:
`stationary`, `switch`, `fast4`, `drift`, `cycle`, `spike`, `abrupt2/4/8/16`, `learningH`,
`learningFP`.

## Programmatic use

```python
from carm import CARM, CARMConfig, NeuralPredictor, standard_games
from carm.opponents import make_episodes

game = standard_games()["RPS"]

predictor = NeuralPredictor(game.observations, seed=5101)
predictor.train(seed=5102)                      # offline, on synthetic Dirichlet data

config = CARMConfig.from_json("carm/configs/paper.json")
batch = make_episodes(game.observations, "switch", 12, seed=5101)
result = CARM(config, predictor).run(game, batch.actions)

print(result.summary())      # reward / risk / prefix / gate / audit
print(result.weights.shape)  # (episodes, horizon, 10)
```

`result` also exposes the traces behind the summary: `reward_trace`, `audit_trace`,
`weights`, `exposures`, `uncertainty` and the realised `history`. Opponents can be
replayed (`opponent="fixed"`), sampled as payoff-minimising (`"greedy"`), or driven by the
two learning rules (`"learningH"`, `"learningFP"`).

## Configuration

`carm/configs/paper.json` holds the values locked for the paper:

| Field | Value | Meaning |
| --- | --- | --- |
| `beta` | 0.03 | payoff-softmax temperature of the responses |
| `eta` | 2.0 | learning rate of the reward-weighted mixture |
| `share` | 0.02 | fixed-share mixing weight |
| `audit_window` | 4 | short context length `w` |
| `audit_threshold` | 0.2 | total-variation threshold `tau` |
| `epsilon` | 0.05 | cumulative risk allowance |
| `horizon` | 128 | rounds per episode |
| `long_window` | 64 | long context length |
| `expert_stages` | 0.08 / 0.23 / 0.70 | softening of the three cumulative-payoff responses |

`CARMConfig.to_json` / `from_json` round-trip these fields, so an experiment can be
described by a single file.

## Repository layout

```
carm/
  games.py        repeated zero-sum games, minimax solver, standard suite
  opponents.py    opponent processes and action sampling
  predictor.py    frozen neural predictor and its offline training
  agent.py        CARM: candidate responses, reward weighting, credit gate
  configs/        locked hyperparameters
scripts/
  run_demo.py     one-game demo with metrics and CSV output
  train_predictor.py  train and store a predictor (.npz)
tests/
  test_carm.py    prefix-floor guarantee, determinism, gate behaviour, config
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests check the prefix floor on several opponent processes, reproducibility given a
seed, that the gate limits the first-round proposal, that the mixture weights stay on the
simplex, and the configuration round-trip.

## Scope

The implementation targets repeated normal-form zero-sum games with a known payoff matrix
and post-round observation of the opponent action. Counterfactual payoffs for all
candidates can therefore be evaluated directly, which is what makes the full-information
reward update possible. Extensions to uncertain payoffs, general-sum games, or
imperfect-information extensive-form games are outside the scope of this code.

## License

MIT — see `LICENSE`.
