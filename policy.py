"""Rule-based supervisor. Plain code, no model.

Used three ways: as the free "Rule-based" brain, as the fallback when a language model
proposes something invalid or already tried, and as the baseline to compare models against.
It reads the same diagnostics a language model would and returns the same decision shape.
"""
from . import tools

ZERO = 0.0005  # permutation importance at or below this counts as "no signal"


def ladder(task):
    """Model setups to try, in order. Cheapest and most informative first."""
    bal = task == "classification"

    def e(model, n, depth, lr, reg, balance=bal):
        return {"model": model, "n_estimators": n, "max_depth": depth,
                "learning_rate": lr, "regularization": reg, "balance_classes": balance}

    steps = []
    if bal:
        steps.append(e("linear", 100, 0, 0.1, 1.0))
    steps += [e("boosting", 200, 3, 0.05, 1.0), e("random_forest", 300, 8, 0.1, 1.0),
              e("boosting", 300, 4, 0.05, 2.0), e("boosting", 400, 3, 0.03, 1.0),
              e("boosting", 200, 2, 0.1, 5.0), e("random_forest", 500, 0, 0.1, 1.0)]
    return steps


def next_untried(task, tried):
    seen = {tools.experiment_key(t) for t in tried}
    for exp in ladder(task):
        if tools.experiment_key(exp) not in seen:
            return exp
    return None


def feature_proposals(ctx):
    """Drop columns with no measurable signal; add ratios of the strongest numeric columns."""
    imp = ctx["latest"]["importance"]
    operands = set(ctx["feature_operands"])
    zeros = [d["feature"] for d in imp if d["importance"] <= ZERO]
    zeros = zeros[: max(len(imp) - 3, 0)]  # always leave a few columns
    top = [d["feature"] for d in imp if d["feature"] in operands and d["importance"] > ZERO][:2]
    feats = []
    if len(top) == 2:
        a, b = top
        feats.append({"name": f"{a}_per_{b}", "left": a, "op": "divide", "right": b,
                      "reason": f"ratio of the two strongest numeric columns ({a}, {b})"})
        feats.append({"name": f"{b}_per_{a}", "left": b, "op": "divide", "right": a,
                      "reason": f"inverse ratio of the two strongest numeric columns ({a}, {b})"})
    return zeros, feats


def diagnose(ctx):
    lat = ctx["latest"]
    cv, train, gap = lat["cv"], lat["train"], lat["gap"]
    if gap > 0.15:
        why = "the model fits its training data far better than unseen data, which is overfitting"
    elif train < ctx["target_score"]:
        why = "it scores low even on its own training data, so the model or features are too weak"
    else:
        why = "training and validation scores are close, so the gain must come from better signal"
    return f"CV {cv:.3f} against train {train:.3f} (gap {gap:.3f}): {why}."


def decide(ctx):
    """Return a decision dict shaped like the Review schema."""
    task = ctx["task"]
    best = ctx["best"]
    base = {"diagnosis": diagnose(ctx), "drop_columns": [], "new_features": []}
    if ctx["feature_edits_made"] == 0 and len(ctx["history"]) >= 3 and ctx["rounds_left"] >= 2:
        drops, feats = feature_proposals(ctx)
        if drops or feats:
            return {**base, "action": "improve_features", "next_experiment": best["experiment"],
                    "drop_columns": drops, "new_features": feats,
                    "reason": "Models alone have plateaued; trying to remove noise columns and "
                              "add ratios of the strongest numeric columns."}
    nxt = next_untried(task, ctx["tried_with_current_plan"])
    if nxt is not None:
        return {**base, "action": "improve_model", "next_experiment": nxt,
                "reason": f"Trying the next untested setup: {nxt['model']}."}
    return {**base, "action": "finish", "next_experiment": best["experiment"],
            "reason": "Every built-in model setup has been tried on this plan."}
