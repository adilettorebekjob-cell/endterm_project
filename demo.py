"""SIS Endterm: compare six Kazakh training voices on a fixed Russian test set."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tables():
    folder = Path(__file__).resolve().parent
    pairs = {(int(r["a"]), int(r["b"])): (float(r["swap"]), float(r["repeat"]))
             for r in read_csv(folder / "pairs.csv")}
    ranking = {(r["generator"], r["human"]): (float(r["before"]), float(r["after"]))
               for r in read_csv(folder / "ranking.csv")}
    if set(pairs) != set(combinations(range(6), 2)) or len(ranking) != 4:
        raise ValueError("Expected 15 voice pairs and 4 test conditions.")
    return pairs, ranking


def report(pairs, ranking, generator):
    print("\nKAZAKH TRAINING VOICE  ->  RUSSIAN DEEPFAKE DETECTION")
    print("16 of 320 training clips change. The Russian test clips stay fixed.")
    print("\n1. How far did AUC move?   Adjusted = swap - same-voice repeat")
    print("   Code 5       Pairs      Swap    Repeat   Adjusted")
    adjusted = {}
    for group, enters in [("enters", True), ("stays", False)]:
        rows = [values for pair, values in pairs.items() if (5 in pair) == enters]
        swap, repeat = map(mean, zip(*rows))
        adjusted[group] = swap - repeat
        print(f"   {group:<12} {len(rows):>4}   {swap:>7.5f}   {repeat:>7.5f}    {adjusted[group]:>7.5f}")
    contrast = adjusted["enters"] - adjusted["stays"]
    print(f"   Difference in sensitivity T = {contrast:.5f} AUC")
    print("\n2. Which way did AUC move when code 5 entered training?")
    print("   Generator     Human     Before     After     Change")
    for (family, human), (before, after) in ranking.items():
        if generator == "all" or family == generator:
            print(f"   {family:<13} {human:<7}  {before:.5f}   {after:.5f}   {after-before:+.5f}")
    print("\n   Positive change = better ranking. T measures magnitude only.")
    return contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generator", nargs="?", default="all", choices=["all", "XTTS", "Fish Speech"])
    parser.add_argument("--live", type=Path, metavar="RUNS", help="score private cached XLS-R features")
    args = parser.parse_args()
    pairs, ranking = tables()
    if args.live:
        from live import evaluate
        computed = evaluate(args.live)
        for actual, expected in zip(computed, (pairs, ranking)):
            if actual.keys() != expected.keys() or any(
                abs(x-y) > 1e-10 for key in expected for x, y in zip(actual[key], expected[key])
            ):
                raise ValueError("Local inference differs from the submitted tables.")
        pairs, ranking = computed
        print("Verified all 15 pairs and 4 test conditions against the submitted results.")
    else:
        print("Offline analysis | Recomputing from aggregate CSVs, no audio inference.")
    report(pairs, ranking, args.generator)


if __name__ == "__main__":
    main()
