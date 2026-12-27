"""Run the prep agent on a file and show what it did.

python -m dsteam.run_prep examples/demo_churn.csv --target churned --brain heuristic
"""
import argparse
import json
from pathlib import Path

from . import tools
from .brain import get_brain
from .memory import Memory
from .prep_agent import PrepAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--target", required=True)
    ap.add_argument("--brain", choices=["claude", "gemini", "ollama", "heuristic"], default=None)
    ap.add_argument("--model", default=None, help="model name for ollama or gemini")
    ap.add_argument("--feedback", default="")
    ap.add_argument("--out", default="runs/prep_plan.json")
    ap.add_argument("--remember", action="store_true", help="save a lesson to long-term memory")
    args = ap.parse_args()

    train, _holdout, task = tools.split_train(tools.load(args.path), args.target)

    brain = get_brain(args.brain, args.model)
    memory = Memory()
    result = PrepAgent(brain, memory).run(train, args.target, args.feedback)

    print("\n=== Leakage scan ===")
    for f in result.scan:
        print(f"  [{f['action']:6}] {f['column']}: {f['kind']} - {f['detail']}")
    print(f"\n=== Plan (attempts: {result.attempts}) ===\n{result.summary()}")

    y, X = train[args.target], train.drop(columns=args.target)
    metric = tools.METRIC[task]
    print(f"\n=== Linear baseline, 5-fold CV {metric} on training data ===")
    for label, plan in (("no preparation", tools.NAIVE_PLAN), ("agent's plan", result.plan)):
        s = tools.score(tools.build(plan, tools.BASELINE, task), X, y, task)
        print(f"  {label:15} cv={s['cv']:.3f} (+/-{s['std']:.3f})  train={s['train']:.3f}")
    print("  A suspiciously high 'no preparation' score usually means leakage.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result.plan, indent=2))
    print(f"\nPlan saved to {args.out}")
    if args.remember:
        memory.remember(task, X.columns, {"drop": result.plan["drop_columns"],
                                          "features": result.plan["features"], "cv": s["cv"]})
        print("Lesson saved to memory.db")
    if hasattr(brain, "tokens"):
        print(f"Tokens used: {brain.tokens}")


if __name__ == "__main__":
    main()
