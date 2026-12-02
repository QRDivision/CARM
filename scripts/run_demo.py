#!/usr/bin/env python
"""Run CARM on one game and one opponent process.

Example
-------
    python scripts/run_demo.py --game RPS --condition switch --episodes 12 \
        --seed 5101 --out results/demo

The script trains a predictor from scratch unless ``--predictor`` is given, plays
one episode batch, prints the metrics, and writes them to ``<out>/episodes.csv``
together with a resolved copy of the configuration.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carm import CARM, CARMConfig, NeuralPredictor, random_game, standard_games  # noqa: E402
from carm.opponents import CONDITIONS, make_episodes  # noqa: E402


def resolve_game(name: str):
    games = standard_games()
    if name in games:
        return games[name]
    if name.lower().startswith("random"):
        rows, columns = name.lower().replace("random", "").split("x")
        return random_game(int(rows), int(columns), seed=73001)
    raise SystemExit(f"unknown game {name!r}; choose from {sorted(games)} or Random<rows>x<columns>")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", default="RPS")
    parser.add_argument("--condition", default="switch", choices=CONDITIONS)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=5101, help="seed of the opponent stream")
    parser.add_argument("--config", type=Path, default=ROOT / "carm" / "configs" / "paper.json")
    parser.add_argument("--predictor", type=Path, default=None,
                        help="path to a trained predictor (.npz); trains one if omitted")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "demo")
    args = parser.parse_args()

    game = resolve_game(args.game)
    config = CARMConfig.from_json(args.config)

    if args.predictor:
        predictor = NeuralPredictor.load(args.predictor)
        training = None
    else:
        predictor = NeuralPredictor(game.observations, seed=args.seed)
        print(f"training predictor on {game.observations} actions ...", flush=True)
        training = predictor.train(seed=args.seed + 1)
        print(f"  held-out Brier score: {training['heldout_brier']:.4f}", flush=True)

    batch = make_episodes(game.observations, args.condition, args.episodes, seed=args.seed)
    opponent = args.condition if args.condition.startswith("learning") else "fixed"
    agent = CARM(config, predictor)
    result = agent.run(game, batch.actions, opponent=opponent)

    print(f"\n{game.name} | {args.condition} | {args.episodes} episodes | "
          f"epsilon={config.epsilon}")
    for key, value in result.summary().items():
        print(f"  {key:<8s} {value:+.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "episodes.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "reward", "risk", "prefix", "gate", "audit"])
        for i in range(len(result.reward)):
            writer.writerow([i, result.reward[i], result.risk[i], result.prefix[i],
                             result.gate[i], result.audit[i]])
    (args.out / "config.json").write_text(json.dumps({
        "game": game.name,
        "matrix": game.matrix.tolist(),
        "value": game.value,
        "condition": args.condition,
        "episodes": args.episodes,
        "seed": args.seed,
        "carm": config.as_dict(),
        "predictor": {"trained_here": training is not None,
                      "heldout_brier": None if training is None else training["heldout_brier"]},
        "summary": result.summary(),
        "versions": {"numpy": np.__version__},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out / 'episodes.csv'}")


if __name__ == "__main__":
    main()
