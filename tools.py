"""Deterministic tools. No LLM in here: everything is plain pandas and scikit-learn."""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector as select
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

METRIC = {"classification": "f1_macro", "regression": "r2"}
BASELINE = {"model": "linear", "n_estimators": 100, "max_depth": 0,
            "learning_rate": 0.1, "regularization": 1.0, "balance_classes": False}
NAIVE_PLAN = {"drop_columns": [], "date_columns": [], "numeric_impute": "median",
              "features": [], "keep_despite_leak_warning": [], "rationale": "no preparation"}
_DATE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")


# ---------- loading and profiling ----------

def load(path):
    path = str(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_excel(path)


def task_of(y):
    numeric = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    return "regression" if numeric and y.nunique() > 10 else "classification"


def split_train(df, target, test_size=0.2):
    """Clean the file, then hold out a test set the agents never see.
    Returns (train, holdout, task)."""
    from sklearn.model_selection import train_test_split
    df = df.drop_duplicates().dropna(subset=[target])
    task = task_of(df[target])
    train, holdout = train_test_split(
        df, test_size=test_size, random_state=42,
        stratify=df[target] if task == "classification" else None)
    return train, holdout, task


def _is_text(s):
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                or pd.api.types.is_datetime64_any_dtype(s))


def looks_like_date(s):
    if not _is_text(s):
        return False
    sample = s.dropna().astype(str).head(200)
    return len(sample) > 0 and sample.str.match(_DATE).mean() >= 0.9


def profile(X):
    """Column summaries only. No raw rows ever leave this function."""
    out = {"rows": int(len(X)), "columns": {}}
    for c in X.columns:
        s = X[c]
        info = {"dtype": str(s.dtype), "missing": round(float(s.isna().mean()), 3),
                "unique": int(s.nunique())}
        if pd.api.types.is_bool_dtype(s):
            info["kind"] = "boolean"
        elif pd.api.types.is_numeric_dtype(s):
            info["kind"] = "numeric"
            if s.notna().any():
                info.update(min=float(s.min()), mean=float(s.mean()), max=float(s.max()))
        elif pd.api.types.is_datetime64_any_dtype(s):
            info["kind"] = "datetime"
        else:
            info["kind"] = "text"
            info["looks_like_date"] = bool(looks_like_date(s))
        out["columns"][c] = info
    return out


# ---------- leakage scan ----------

def _codes(s):
    """Turn a column into numbers a tree can split on. None means skip the column."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float).to_numpy()
    if pd.api.types.is_numeric_dtype(s):
        v = s.astype(float)
        return v.fillna(v.min() - 1 if v.notna().any() else 0).to_numpy()
    if pd.api.types.is_datetime64_any_dtype(s) or looks_like_date(s):
        return None
    return pd.factorize(s.astype(object))[0].astype(float)


def _single_feature_score(code, y, task):
    clf = task == "classification"
    tree = (DecisionTreeClassifier if clf else DecisionTreeRegressor)(max_depth=4, random_state=0)
    try:
        return float(cross_val_score(tree, code.reshape(-1, 1), y, cv=3,
                                     scoring="balanced_accuracy" if clf else "r2").mean())
    except ValueError:
        return None


def leakage_scan(X, y, task, max_rows=5000):
    """Flag constant, ID-like and target-leaking columns. Each finding has an action:
    'drop' (must be dropped unless deliberately kept) or 'review' (judgement call)."""
    if len(X) > max_rows:
        idx = X.sample(max_rows, random_state=0).index
        X, y = X.loc[idx], y.loc[idx]
    findings = []
    for c in X.columns:
        s = X[c]
        n = s.nunique(dropna=True)
        if n <= 1:
            findings.append({"column": c, "kind": "constant", "action": "drop",
                             "detail": "one value only"})
            continue
        is_date = pd.api.types.is_datetime64_any_dtype(s) or looks_like_date(s)
        if (not is_date and not pd.api.types.is_float_dtype(s)
                and not pd.api.types.is_bool_dtype(s) and n / len(s) > 0.95):
            findings.append({"column": c, "kind": "id_like", "action": "drop",
                             "detail": f"{n} distinct values in {len(s)} rows"})
            continue
        code = _codes(s)
        if code is None:
            continue
        score = _single_feature_score(code, y, task)
        if score is None:
            continue
        if score >= 0.97:
            findings.append({"column": c, "kind": "possible_leak", "action": "drop",
                             "detail": f"this column alone predicts the target (score {score:.3f})"})
        elif score >= 0.85:
            findings.append({"column": c, "kind": "very_strong_predictor", "action": "review",
                             "detail": f"alone scores {score:.3f}; check it is known at prediction time"})
    return findings


# ---------- applying a plan ----------

def _date_parts(c):
    return [f"{c}_year", f"{c}_month"]


def transform(X, plan):
    """Dates -> year and month, then engineered features, then drops. Row-wise only,
    so it is safe to run before the train/validation split of a pipeline."""
    X = X.copy()
    for c in plan["date_columns"]:
        if c in X:
            d = pd.to_datetime(X[c], errors="coerce", format="mixed")
            X[c + "_year"], X[c + "_month"] = d.dt.year.astype(float), d.dt.month.astype(float)
            X = X.drop(columns=c)
    ops = {"add": "add", "subtract": "sub", "multiply": "mul", "divide": "div"}
    for f in plan["features"]:
        a, b = f["left"], f["right"]
        if a in X and b in X and all(pd.api.types.is_numeric_dtype(X[k]) for k in (a, b)):
            right = X[b].astype(float)
            if f["op"] == "divide":
                right = right.replace(0, np.nan)
            X[f["name"]] = getattr(X[a].astype(float), ops[f["op"]])(right)
    X = X.drop(columns=plan["drop_columns"], errors="ignore")
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def _logistic(reg, balanced=False):
    """scikit-learn 1.10 renamed C to alpha (alpha = 1 / C). Support old and new versions."""
    weight = "balanced" if balanced else None
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / reg, max_iter=3000, class_weight=weight)
    return LogisticRegression(C=reg, max_iter=3000, class_weight=weight)


def build(plan, exp, task):
    clf = task == "classification"
    trees = min(max(exp["n_estimators"], 50), 500)
    depth = exp["max_depth"] if exp["max_depth"] > 0 else None
    reg = max(exp["regularization"], 0.001)
    lr = min(max(exp["learning_rate"], 0.01), 0.3)
    weight = "balanced" if (clf and exp.get("balance_classes")) else None
    if exp["model"] == "linear":
        model = _logistic(reg, weight is not None) if clf else Ridge(alpha=reg)
    elif exp["model"] == "random_forest":
        cls = RandomForestClassifier if clf else RandomForestRegressor
        extra = {"class_weight": weight} if clf else {}
        model = cls(n_estimators=trees, max_depth=depth, random_state=42, n_jobs=-1, **extra)
    else:
        cls = HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor
        extra = {"class_weight": weight} if clf else {}
        model = cls(max_iter=trees, max_depth=depth, learning_rate=lr,
                    l2_regularization=reg, random_state=42, **extra)
    num = Pipeline([("fill", SimpleImputer(strategy=plan["numeric_impute"])),
                    ("scale", StandardScaler())])
    cat = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                             max_categories=30, sparse_output=False))])
    columns = ColumnTransformer([("num", num, select(dtype_include="number")),
                                 ("cat", cat, select(dtype_exclude="number"))])
    return Pipeline([("features", FunctionTransformer(transform, kw_args={"plan": plan})),
                     ("columns", columns), ("model", model)])


def _splitter(task, folds=5):
    from sklearn.model_selection import KFold, StratifiedKFold
    return (StratifiedKFold if task == "classification" else KFold)(
        folds, shuffle=True, random_state=0)


def score(pipe, X, y, task):
    r = cross_validate(pipe, X, y, cv=_splitter(task), scoring=METRIC[task],
                       return_train_score=True, error_score="raise")
    return {"cv": float(r["test_score"].mean()), "std": float(r["test_score"].std()),
            "train": float(r["train_score"].mean())}


# ---------- evaluation with diagnostics (what the supervisor looks at) ----------

def _metric(y_true, y_pred, task):
    from sklearn.metrics import f1_score, r2_score
    if task == "classification":
        return float(f1_score(y_true, y_pred, average="macro"))
    return float(r2_score(y_true, y_pred))


def experiment_key(exp):
    """Identity of a model setup, ignoring settings the chosen model does not use."""
    m, bal = exp["model"], bool(exp.get("balance_classes", False))
    if m == "linear":
        return ("linear", round(float(exp["regularization"]), 3), bal)
    if m == "random_forest":
        return (m, int(exp["n_estimators"]), int(exp["max_depth"]), bal)
    return (m, int(exp["n_estimators"]), int(exp["max_depth"]),
            round(float(exp["learning_rate"]), 3), round(float(exp["regularization"]), 3), bal)


def plan_signature(plan):
    return (tuple(sorted(plan["drop_columns"])), tuple(sorted(plan["date_columns"])),
            plan["numeric_impute"],
            tuple(sorted((f["name"], f["left"], f["op"], f["right"]) for f in plan["features"])))


def clean_experiment(exp):
    """Clamp a proposed experiment into the ranges the pipeline supports."""
    e = dict(exp)
    e["n_estimators"] = int(min(max(e["n_estimators"], 50), 500))
    e["max_depth"] = int(min(max(e["max_depth"], 0), 20))
    e["learning_rate"] = float(min(max(e["learning_rate"], 0.01), 0.3))
    e["regularization"] = float(min(max(e["regularization"], 0.001), 100))
    e["balance_classes"] = bool(e.get("balance_classes", False))
    return e


def _importance(pipe, Xv, yv, task, rows=1500):
    """Permutation importance per column AFTER the plan was applied, so engineered
    features and date parts are visible by name."""
    from sklearn.inspection import permutation_importance
    if len(Xv) > rows:
        Xv = Xv.sample(rows, random_state=0)
        yv = yv.loc[Xv.index]
    Xt = pipe.named_steps["features"].transform(Xv)
    r = permutation_importance(pipe[1:], Xt, yv, scoring=METRIC[task], n_repeats=2, random_state=0)
    return pd.Series(r.importances_mean, index=Xt.columns)


def evaluate(plan, exp, X, y, task, folds=5):
    """Cross-validate and also explain: train score, per-class results, feature importance."""
    from sklearn.metrics import classification_report
    clf = task == "classification"
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    oof, tests, trains, imps = [None] * len(y), [], [], []
    for tr, va in _splitter(task, folds).split(X, y):
        pipe = build(plan, exp, task).fit(X.iloc[tr], y.iloc[tr])
        pred = pipe.predict(X.iloc[va])
        for i, p in zip(va, pred):
            oof[i] = p
        tests.append(_metric(y.iloc[va], pred, task))
        trains.append(_metric(y.iloc[tr], pipe.predict(X.iloc[tr]), task))
        imps.append(_importance(pipe, X.iloc[va], y.iloc[va], task))
    imp = pd.concat(imps, axis=1)
    importance = [{"feature": str(k), "importance": float(m), "std": float(sd)}
                  for k, m, sd in zip(imp.index, imp.mean(axis=1), imp.std(axis=1).fillna(0))]
    importance.sort(key=lambda d: -d["importance"])
    out = {"cv": float(np.mean(tests)), "std": float(np.std(tests)), "train": float(np.mean(trains)),
           "importance": importance, "per_class": [], "regression": {}}
    oof = np.array(oof)
    if clf:
        rep = classification_report(y, oof, output_dict=True, zero_division=0)
        out["per_class"] = [{"class": k, "precision": float(v["precision"]), "recall": float(v["recall"]),
                             "f1": float(v["f1-score"]), "support": int(v["support"])}
                            for k, v in rep.items() if k not in ("accuracy", "macro avg", "weighted avg")]
    else:
        err = y.to_numpy(dtype=float) - oof.astype(float)
        out["regression"] = {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean()))}
    return out


def shap_importance(pipe, X, rows=150, background=50):
    """Mean |SHAP value| per plan column. Optional: returns ([], reason) if unavailable. Never raises."""
    try:
        import shap
    except ImportError:
        return [], "SHAP is not installed (pip install shap)"
    try:
        Xs = X.sample(min(rows, len(X)), random_state=0)
        Xt = pipe.named_steps["features"].transform(Xs)
        Z = pipe.named_steps["columns"].transform(Xt)
        names = list(pipe.named_steps["columns"].get_feature_names_out())
        model = pipe[-1]
        if type(model).__name__.startswith("HistGradientBoosting"):  # tree shortcut fails on these
            fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
            explainer = shap.Explainer(fn, Z[:background])
        else:
            explainer = shap.Explainer(model, Z[:background])
        values = np.abs(explainer(Z).values)
        if values.ndim == 3:
            values = values.mean(axis=2)
        totals, sources = {}, list(Xt.columns)
        for name, v in zip(names, values.mean(axis=0)):
            rest = name.split("__", 1)[1]
            if name.startswith("cat__"):  # fold one-hot columns back into their source column
                owners = [c for c in sources if rest == c or rest.startswith(c + "_")]
                rest = max(owners, key=len) if owners else rest
            totals[rest] = totals.get(rest, 0.0) + float(v)
        return [{"feature": k, "importance": v}
                for k, v in sorted(totals.items(), key=lambda kv: -kv[1])], ""
    except Exception as e:  # noqa: BLE001 - explanation is a bonus; it must never break a run
        return [], f"SHAP failed: {type(e).__name__}: {e}"


def apply_edits(plan, drop_columns, new_features, X, y, task, scan, target):
    """Apply a reviewer's suggested plan changes one at a time, keeping only the valid ones.
    Returns (new_plan, applied, rejected) as plain-English lists."""
    cur = {**plan, "drop_columns": list(plan["drop_columns"]), "features": list(plan["features"])}
    applied, rejected = [], []
    for c in drop_columns:
        feats = [f["name"] for f in cur["features"]]
        if c in feats:  # dropping an engineered feature = removing it from the plan
            cur = {**cur, "features": [f for f in cur["features"] if f["name"] != c]}
            applied.append(f"removed feature '{c}'")
            continue
        if c in cur["drop_columns"]:
            rejected.append(f"drop '{c}': already dropped")
            continue
        trial = {**cur, "drop_columns": cur["drop_columns"] + [c]}
        issues = validate_plan(trial, X, y, task, scan, target)
        if issues:
            rejected.append(f"drop '{c}': {issues[0]}")
        else:
            cur = trial
            applied.append(f"dropped '{c}'")
    for f in new_features:
        f = dict(f)
        trial = {**cur, "features": cur["features"] + [f]}
        issues = validate_plan(trial, X, y, task, scan, target)
        if issues:
            rejected.append(f"feature '{f.get('name')}': {issues[0]}")
        else:
            cur = trial
            applied.append(f"added feature '{f['name']}' = {f['left']} {f['op']} {f['right']}")
    return cur, applied, rejected


# ---------- checking and repairing a plan ----------

def validate_plan(plan, X, y, task, scan, target):
    """Return a list of problems in plain English. Empty list means the plan is usable."""
    issues, cols = [], set(X.columns)
    derived = {p for c in plan["date_columns"] if c in cols for p in _date_parts(c)}
    made = {f["name"] for f in plan["features"]}
    for key in ("drop_columns", "date_columns", "keep_despite_leak_warning"):
        allowed = cols | derived | made if key == "drop_columns" else cols
        for c in plan[key]:
            if c == target:
                issues.append(f"{key} contains the target column '{target}'")
            elif c not in allowed:
                issues.append(f"{key} names '{c}', which is not a column in the data")
    names = set()
    for f in plan["features"]:
        n = f["name"]
        if n in cols or n in derived or n in names:
            issues.append(f"feature name '{n}' already exists; choose a new name")
        names.add(n)
        for side in (f["left"], f["right"]):
            if side == target:
                issues.append(f"feature '{n}' uses the target column")
            elif side not in cols and side not in derived:
                issues.append(f"feature '{n}' uses unknown column '{side}'")
            elif side in cols and not pd.api.types.is_numeric_dtype(X[side]):
                issues.append(f"feature '{n}' uses '{side}', which is not numeric")
    dropped, kept = set(plan["drop_columns"]), set(plan["keep_despite_leak_warning"])
    for f in scan:
        if f["action"] == "drop" and f["column"] not in dropped | kept:
            issues.append(f"'{f['column']}' is {f['kind']} ({f['detail']}) and must be dropped, "
                          "or listed in keep_despite_leak_warning with a reason")
    if not issues:  # dry run on a small sample proves the plan actually executes
        try:
            sample = X.sample(min(400, len(X)), random_state=0)
            ys = y.loc[sample.index]
            if ys.nunique() > 1:
                build(plan, BASELINE, task).fit(sample, ys)
        except Exception as e:  # noqa: BLE001 - any failure is feedback for the agent
            issues.append(f"the plan failed on a sample of the data: {type(e).__name__}: {e}")
    return issues


def repair_plan(plan, X, scan, target):
    """Last resort when the agent keeps failing: remove what is invalid, add what is required.
    Returns the repaired plan and a list of what changed, so the human can see it."""
    plan, repairs, cols = {**plan}, [], set(X.columns)
    for key in ("date_columns", "keep_despite_leak_warning"):
        good = [c for c in plan[key] if c in cols and c != target]
        if len(good) != len(plan[key]):
            repairs.append(f"removed unknown columns from {key}")
        plan[key] = good
    derived = {p for c in plan["date_columns"] for p in _date_parts(c)}
    ok, names = [], set()
    for f in plan["features"]:
        sides_ok = all((s in cols or s in derived) and s != target
                       and (s in derived or pd.api.types.is_numeric_dtype(X[s]))
                       for s in (f["left"], f["right"]))
        if sides_ok and f["name"] not in cols | derived | names:
            ok.append(f)
            names.add(f["name"])
        else:
            repairs.append(f"removed invalid feature '{f['name']}'")
    plan["features"] = ok
    allowed = cols | derived | names
    good = [c for c in plan["drop_columns"] if c in allowed and c != target]
    if len(good) != len(plan["drop_columns"]):
        repairs.append("removed unknown columns from drop_columns")
    plan["drop_columns"] = good
    need = [f["column"] for f in scan if f["action"] == "drop"
            and f["column"] not in set(plan["drop_columns"]) | set(plan["keep_despite_leak_warning"])]
    if need:
        plan["drop_columns"] = plan["drop_columns"] + need
        repairs.append(f"added required drops: {need}")
    return plan, repairs
