#!/usr/bin/env python
"""Train a neural opponent predictor and store it as ``.npz``.

Example
-------
    python scripts/train_predictor.py --actions 3 --seed 9001 --out models/rps.npz
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carm import NeuralPredictor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--actions", type=int, required=True,
                        help="number of opponent actions")
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--examples", type=int, default=12000)
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "predictor.npz")
    args = parser.parse_args()

    model = NeuralPredictor(args.actions, seed=args.seed)
    log = model.train(args.seed + 1, steps=args.steps, examples=args.examples)
    model.save(args.out)
    print(json.dumps({"out": str(args.out), "heldout_brier": log["heldout_brier"],
                      "final_loss": log["loss_trace"][-1][1] if log["loss_trace"] else None},
                     indent=2))


if __name__ == "__main__":
    main()
