"""Dashboard for the Prep and feature agent.   Run with:  streamlit run app.py"""
import json
import os
import re
import time
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

from dsteam import tools
from dsteam.brain import (DEFAULT_GEMINI_MODEL, DEFAULT_OLLAMA_MODEL, ClaudeBrain, GeminiBrain,
                          gemini_package_status,
                          HeuristicBrain, OllamaBrain, ollama_status)
from dsteam.improver import LoopConfig, run_improvement
from dsteam.memory import Memory
from dsteam.prep_agent import PrepAgent, PrepPlanError

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).parent
ss = st.session_state

st.set_page_config(page_title="Prep agent", layout="wide")
st.title("Prep and feature agent")
st.caption("Upload data, let the agent propose a preparation plan, then check every decision "
           "before it is used.")

BRAINS = {"Ollama (free, runs on this computer)": "ollama",
          "Rule-based (free, no model)": "heuristic",
          "Claude API (paid)": "claude",
          "Gemini API (free tier available)": "gemini"}


# ---------------------------------------------------------------- helpers

def reset_results():
    for k in ("history", "train", "holdout", "task", "naive_scores", "approved", "improvement"):
        ss.pop(k, None)


def read_upload(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith(".parquet"):
        return pd.read_parquet(file)
    return pd.read_excel(file)


def env_key(kind):
    names = {"claude": ["ANTHROPIC_API_KEY"], "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"]}[kind]
    return next((os.environ[n] for n in names if os.environ.get(n)), "")


def api_key(kind):
    """Environment variable first, then the box in the sidebar. Never saved to disk."""
    return env_key(kind) or ss.get(f"key_{kind}", "")


def key_box(kind, title, env_name, extra=""):
    """Show the key field. It must be drawn on EVERY run: Streamlit forgets the value of a
    box that stops being drawn, which would lose the key a few clicks after it was pasted."""
    if env_key(kind):
        st.success(f"API key found in the {env_name} environment variable. {extra}".strip())
        return
    st.text_input(title, type="password", key=f"key_{kind}",
                  help="Kept in memory for this browser session only. Never saved to disk.")
    if ss.get(f"key_{kind}"):
        st.success(f"API key found (entered above). {extra}".strip())
    else:
        st.warning(f"Paste a key above, or set {env_name} and restart the app.")


def make_brain(kind, model):
    if kind == "ollama":
        return OllamaBrain(model)
    if kind == "claude":
        import anthropic
        return ClaudeBrain(anthropic.Anthropic(api_key=api_key("claude"), max_retries=4))
    if kind == "gemini":
        return GeminiBrain(model, api_key=api_key("gemini"))
    return HeuristicBrain()


def safe_scores(plan, X, y, task):
    return tools.score(tools.build(plan, tools.BASELINE, task), X, y, task)


def friendly_error(e, kind):
    text = f"{type(e).__name__}: {e}"
    if isinstance(e, ImportError):
        fix = ("pip install google-genai" if kind == "gemini" or "genai" in str(e)
               else "pip install -r requirements.txt")
        return f"A required Python package is missing. Run: {fix}   then restart the app.\n\n" + text
    if kind == "ollama" and any(w in text.lower() for w in ("connect", "refused", "10061")):
        return "Could not reach Ollama. Open the Ollama app, then run the agent again.\n\n" + text
    low = text.lower()
    if kind in ("claude", "gemini") and any(w in low for w in ("api_key", "api key", "authentication",
                                                               "401", "403", "permission", "invalid")):
        return "The service rejected the API key. Check it, or create a new one.\n\n" + text
    if kind == "gemini" and any(w in low for w in ("429", "quota", "resource_exhausted", "rate")):
        return ("Gemini's free-tier limit was reached. Wait a minute and run again, or use a "
                "different model name. Your limits are shown in Google AI Studio.\n\n" + text)
    if kind == "gemini" and any(w in low for w in ("404", "not found", "not supported")):
        return ("Google does not recognise that model name. Change the 'Gemini model' box to one "
                "listed in Google AI Studio.\n\n" + text)
    return text


def run_agent(kind, label, model, feedback=""):
    """Run the agent once and append the result to the session history."""
    if "history" not in ss or not feedback:  # a fresh run starts a new history
        ss.history = []
        ss.run_target = ss.target
        ss.train, ss.holdout, ss.task = tools.split_train(ss.df, ss.run_target)
        ss.pop("improvement", None)
        ss.pop("approved", None)
    train, target = ss.train, ss.run_target
    X, y = train.drop(columns=target), train[target]
    previous = ss.history[-1]["result"].plan if (ss.history and feedback) else None
    started = time.time()
    with st.status("The agent is working...", expanded=True) as status:
        try:
            brain = make_brain(kind, model)
            slot = None
            if kind == "ollama":
                st.caption("A local model on a computer without a graphics card can take several "
                           "minutes per attempt. The counter below shows it is still working.")
                slot = st.empty()
                slot.write("Waiting for the model to read the data and start answering...")
                brain.on_progress = lambda n, secs: slot.write(
                    f"The model is writing its answer: {n} pieces so far, {secs:.0f} seconds elapsed")
            result = PrepAgent(brain, Memory()).run(
                train, target, feedback, previous, log=lambda m: st.write(m))
            if slot is not None:
                slot.empty()
            if "naive_scores" not in ss:
                st.write("Scoring the unprepared data for comparison")
                ss.naive_scores = safe_scores(tools.NAIVE_PLAN, X, y, ss.task)
            st.write("Scoring the agent's plan")
            scores = safe_scores(result.plan, X, y, ss.task)
        except Exception as e:  # noqa: BLE001 - show every failure in the page, not a stack trace
            status.update(label="The agent stopped with an error", state="error")
            ss.error = friendly_error(e, kind)
            return
        status.update(label="Done", state="complete", expanded=False)
    ss.pop("error", None)
    ss.history.append({"version": len(ss.history) + 1, "feedback": feedback, "result": result,
                       "scores": scores, "brain": label, "seconds": time.time() - started})
    st.rerun()


def run_improve(kind, label, model, plan, version, cfg):
    """Run the LangGraph improvement loop, showing each step as it happens."""
    started = time.time()
    rounds = []
    stem = re.sub(r"[^A-Za-z0-9]+", "_", ss.data_name)
    run_dir = ROOT / "runs" / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    with st.status("The supervisor is improving the model...", expanded=True) as status:
        chart = st.empty()
        try:
            brain = make_brain(kind, model)
            if kind == "ollama":
                st.caption("A local model can take minutes per decision. The counter shows it is working.")
                slot = st.empty()
                brain.on_progress = lambda n, secs: slot.write(
                    f"The model is writing its decision: {n} pieces so far, {secs:.0f} seconds elapsed")

            def on_event(node, update):
                for line in update.get("log", []):
                    st.write(line)
                if node == "train":
                    rounds[:] = update["history"]
                    chart.line_chart(pd.DataFrame(
                        {"CV score": [e["cv"] for e in rounds], "Train score": [e["train"] for e in rounds],
                         "Target": [cfg.target_score] * len(rounds)},
                        index=[e["round"] for e in rounds]))

            state = run_improvement(ss.train, ss.holdout, ss.run_target, plan, brain, cfg,
                                    run_dir=run_dir, on_event=on_event)
        except Exception as e:  # noqa: BLE001 - show every failure in the page, not a stack trace
            status.update(label="The improvement run stopped with an error", state="error")
            ss.error = friendly_error(e, kind)
            return
        status.update(label="Done", state="complete", expanded=False)
    ss.pop("error", None)
    if ss.get("remember", True):
        final = state["final"]
        Memory().remember(ss.task, ss.train.drop(columns=ss.run_target).columns,
                          {"drop": final["plan"]["drop_columns"], "features": final["plan"]["features"],
                           "experiment": final["experiment"], "cv": final["cv"]})
    ss.improvement = {"state": state, "cfg": cfg, "brain": label, "version": version,
                  "seconds": time.time() - started, "run_dir": str(run_dir)}
    st.rerun()


def show_improvement(imp, history_versions):
    state, cfg, final = imp["state"], imp["cfg"], imp["state"]["final"]
    rounds = state["history"]
    if final["target_reached"]:
        st.success(f"Target reached: CV score {final['cv']:.3f} is at or above {cfg.target_score:.2f}.")
    else:
        st.warning(f"Target {cfg.target_score:.2f} not reached. {final['stop_reason']} "
                   f"Best CV score: {final['cv']:.3f}. If several different models and feature changes "
                   "all plateau, the limit is usually the data, not the model.")
    if state.get("brain_errors"):
        st.warning(f"The supervisor model could not be reached {len(state['brain_errors'])} time(s); "
                   f"those steps used built-in rules. First error: {state['brain_errors'][0]}")
    a, b, c, d = st.columns(4)
    a.metric("Best CV score", f"{final['cv']:.3f}", f"{final['cv'] - final['first_cv']:+.3f} vs round 1")
    b.metric("Test score (held out)", f"{final['test']:.3f}")
    c.metric("Rounds used", final["rounds"])
    d.metric("Best round", final["best_round"])
    st.caption(f"Used plan version {imp['version']}. Brain: {imp['brain']}. Took {imp['seconds']:.0f} seconds. "
               "The test score comes from data the agents never saw, used once, after the best round was picked.")

    st.subheader("Score by round")
    st.line_chart(pd.DataFrame({"CV score": [e["cv"] for e in rounds], "Train score": [e["train"] for e in rounds],
                                "Target": [cfg.target_score] * len(rounds)}, index=[e["round"] for e in rounds]))
    st.subheader("What the supervisor did, round by round")
    table = pd.DataFrame([{"Round": e["round"], "What changed": "; ".join(e["changed"]),
                           "CV": round(e["cv"], 3), "Train": round(e["train"], 3), "Gap": round(e["gap"], 3),
                           "Why": e["reason"], "Decided by": e["source"] or "-"} for e in rounds])
    best = final["best_round"]
    st.dataframe(table.style.apply(lambda r: ["background-color: rgba(60,180,90,0.22)" if r["Round"] == best else ""]
                                   * len(r), axis=1), hide_index=True)
    with st.expander("The supervisor's diagnosis each round"):
        for e in rounds[1:]:
            st.markdown(f"**Round {e['round']}** ({e['source']}): {e['diagnosis']}")
    with st.expander("Step-by-step log"):
        for line in state["log"]:
            st.write("- " + line)

    left, right = st.columns(2)
    with left:
        st.subheader("What drives the final model")
        st.caption("Permutation importance on the held-out test data: how much the score drops "
                   "when a column is scrambled.")
        st.bar_chart(pd.Series({d["feature"]: d["importance"] for d in final["importance"][:12]}))
    with right:
        st.subheader("SHAP values")
        if final["shap"]:
            st.caption("Average size of each column's push on predictions (mean absolute SHAP value).")
            st.bar_chart(pd.Series({d["feature"]: d["importance"] for d in final["shap"][:12]}))
        else:
            st.write(final["shap_note"] or "Not requested. Tick the SHAP box above and run again.")
    if final["per_class"]:
        st.subheader("Results by class (test data)")
        st.dataframe(pd.DataFrame(final["per_class"]).style.format(
            {"precision": "{:.2f}", "recall": "{:.2f}", "f1": "{:.2f}"}), hide_index=True)
    with st.expander("Final plan and model settings"):
        st.json({"experiment": final["experiment"], "plan": final["plan"]})
    d1, d2 = st.columns(2)
    if final["model_path"] and Path(final["model_path"]).exists():
        d1.download_button("Download trained model", Path(final["model_path"]).read_bytes(),
                           "model.joblib", key="dl_model")
    d2.download_button("Download improved plan (JSON)", json.dumps({"experiment": final["experiment"],
                       "plan": final["plan"]}, indent=2), "improved_plan.json", key="dl_improved")
    st.caption(f"Files saved in {imp['run_dir']}. Only open model files you created yourself.")


def decisions_table(result, X):
    """One row per column saying what the plan does with it and why."""
    plan, scan = result.plan, {f["column"]: f for f in result.scan}
    prof = tools.profile(X)["columns"]
    used = {f["left"] for f in plan["features"]} | {f["right"] for f in plan["features"]}
    rows = []
    for c in X.columns:
        if c in plan["drop_columns"]:
            why = f"{scan[c]['kind']}: {scan[c]['detail']}" if c in scan else "chosen by the agent"
            decision = "Drop"
        elif c in plan["date_columns"]:
            decision, why = "Date to year and month", "holds dates"
        else:
            decision, why = "Keep", ""
            if c in scan:
                why = f"{scan[c]['kind']}: {scan[c]['detail']}"
                if c in plan["keep_despite_leak_warning"]:
                    decision = "Keep (warning overridden)"
        if c in used:
            why = (why + "; " if why else "") + "used in a new feature"
        rows.append({"Column": c, "Type": prof[c]["kind"], "Missing": prof[c]["missing"],
                     "Decision": decision, "Why": why})
    df = pd.DataFrame(rows)

    def colour(row):
        shade = {"Drop": "rgba(220,60,60,0.18)", "Date to year and month": "rgba(60,120,220,0.18)",
                 "Keep (warning overridden)": "rgba(240,180,0,0.25)"}.get(row["Decision"], "")
        return [f"background-color: {shade}" if shade else ""] * len(row)

    return df.style.apply(colour, axis=1).format({"Missing": "{:.1%}"})


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("1. Choose a brain")
    label = st.selectbox("Brain", list(BRAINS), key="brain")
    kind = BRAINS[label]
    model = DEFAULT_OLLAMA_MODEL
    if kind == "ollama":
        model = st.text_input("Ollama model", DEFAULT_OLLAMA_MODEL, key="ollama_model")
        ready, message = ollama_status(model)
        if ready:
            st.success(message)
        else:
            st.error(message)
    elif kind == "claude":
        key_box("claude", "Anthropic API key", "ANTHROPIC_API_KEY", "Each run uses paid tokens.")
    elif kind == "gemini":
        model = st.text_input("Gemini model", DEFAULT_GEMINI_MODEL, key="gemini_model",
                              help="Model names change. Check Google AI Studio for current ones.")
        package_ok, package_message = gemini_package_status()
        if not package_ok:
            st.error(package_message)
        key_box("gemini", "Gemini API key", "GEMINI_API_KEY")
        st.caption("Free tier: Google may use prompts to improve its products. Only column names "
                   "and summary statistics are sent, never data rows, but avoid confidential data.")
    else:
        st.info("No model. Follows fixed rules, so it cannot act on your feedback.")

    st.header("2. Choose data")
    upload = st.file_uploader("CSV, Excel or Parquet", type=["csv", "xlsx", "xls", "parquet"],
                              key="upload")
    demo = ROOT / "examples" / "demo_churn.csv"
    if demo.exists() and st.button("Use the demo data (mostly noise)", key="use_demo",
                                   help="Labels here are largely random: the best possible score is about 0.66."):
        ss.df, ss.data_name = pd.read_csv(demo), "demo_churn.csv"
        reset_results()
    demo2 = ROOT / "examples" / "demo_churn_signal.csv"
    if demo2.exists() and st.button("Use demo data with learnable patterns", key="use_demo2",
                                    help="A simple model scores about 0.66; good models and features reach 0.75+."):
        ss.df, ss.data_name = pd.read_csv(demo2), "demo_churn_signal.csv"
        reset_results()
    if upload is not None and ss.get("data_name") != upload.name:
        ss.df, ss.data_name = read_upload(upload), upload.name
        reset_results()

# ---------------------------------------------------------------- main page

if "df" not in ss:
    st.info("Pick a brain and a data file in the sidebar to begin. "
            "The demo data has a planted leaky column, an ID column and text dates.")
    st.stop()

df = ss.df
c1, c2, c3 = st.columns([2, 1, 1])
default = list(df.columns).index("churned") if "churned" in df.columns else len(df.columns) - 1
c1.selectbox("Column to predict (target)", list(df.columns), index=default, key="target")
c2.metric("Rows", f"{len(df):,}")
c3.metric("Columns", df.shape[1])

if st.button("Run the agent", type="primary", key="run"):
    run_agent(kind, label, model)

if "error" in ss:
    st.error(ss.error)

history = ss.get("history", [])
if not history:
    st.subheader("Data preview")
    st.dataframe(df.head(20))
    st.stop()

# ---------------------------------------------------------------- results

version = history[-1]["version"]
if len(history) > 1:
    version = st.selectbox("Plan version", [h["version"] for h in history],
                           index=len(history) - 1, key="version",
                           format_func=lambda v: f"Version {v}" + (" (latest)" if v == len(history) else ""))
entry = history[version - 1]
result, scores = entry["result"], entry["scores"]
plan = result.plan
train = ss.train
X, y = train.drop(columns=ss.run_target), train[ss.run_target]
metric = tools.METRIC[ss.task]

for r in result.repairs:
    st.warning(f"Automatic repair: {r}. The agent could not fix this itself, so check it.")
if plan["keep_despite_leak_warning"]:
    st.warning("The agent kept these flagged columns on purpose: "
               + ", ".join(plan["keep_despite_leak_warning"]) + ". Read its reason below.")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Task", ss.task)
m2.metric("Columns dropped", len(plan["drop_columns"]))
m3.metric("Date columns", len(plan["date_columns"]))
m4.metric("New features", len(plan["features"]))
m5.metric("Attempts", result.attempts)

tab_plan, tab_improve, tab_scan, tab_results, tab_data, tab_hist = st.tabs(
    ["Plan", "Improve the model", "Leakage scan", "Score check", "Data", "History"])

with tab_plan:
    st.subheader("Column by column")
    st.dataframe(decisions_table(result, X), hide_index=True)
    st.subheader("New features")
    if plan["features"]:
        st.dataframe(pd.DataFrame([{"Name": f["name"],
                                    "Formula": f"{f['left']} {f['op']} {f['right']}",
                                    "Reason": f["reason"]} for f in plan["features"]]),
                     hide_index=True)
    else:
        st.write("None proposed.")
    st.subheader("Why the agent chose this")
    st.info(plan["rationale"])
    st.caption(f"Missing numbers are filled with the {plan['numeric_impute']}. "
               f"Brain: {entry['brain']}. Took {entry['seconds']:.0f} seconds.")
    with st.expander("What the agent did, step by step"):
        for line in result.log:
            st.write("- " + line)

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Not right? Ask for changes")
        feedback = st.text_area("What should change?", key="feedback",
                                placeholder="e.g. add a ratio of monthly_spend to support_tickets")
        if st.button("Revise the plan", key="revise", disabled=not feedback.strip()):
            run_agent(kind, label, model, feedback.strip())
        if kind == "heuristic":
            st.caption("The rule-based brain ignores feedback. Pick Ollama or Claude to revise.")
    with right:
        st.subheader("Happy with it? Approve")
        remember = st.checkbox("Remember this for future runs", value=True, key="remember")
        if st.button("Approve and save", type="primary", key="approve"):
            out = ROOT / "runs" / f"{re.sub(r'[^A-Za-z0-9]+', '_', ss.data_name)}_prep_plan.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(plan, indent=2))
            if remember:
                Memory().remember(ss.task, X.columns, {"drop": plan["drop_columns"],
                                                       "features": plan["features"],
                                                       "cv": scores["cv"]})
            ss.approved = str(out)
        if "approved" in ss:
            st.success(f"Saved to {ss.approved}")
        st.download_button("Download plan (JSON)", json.dumps(plan, indent=2),
                           "prep_plan.json", key="download")

with tab_improve:
    st.subheader("Let the supervisor improve the model")
    st.write("It trains this plan, reads the score and diagnostics (train versus validation score, "
             "results per class, feature importance), then changes one thing per round: the model, "
             "its settings, or the features. It repeats until the target score is reached, it runs "
             "out of useful ideas, or it hits the round limit.")
    c1, c2, c3 = st.columns(3)
    target_score = c1.slider("Target score", 0.50, 0.95, 0.72, 0.01, key="target_score",
                             help=f"Measured as {metric} with 5-fold cross-validation (1.0 is perfect).")
    max_rounds = c2.slider("Maximum rounds", 2, 15, 6, key="max_rounds")
    patience = c3.slider("Stop after rounds without gain", 1, 6, 3, key="patience")
    use_shap = st.checkbox("Also compute SHAP values for the final model (slower; needs pip install shap)",
                           key="use_shap")
    if kind == "heuristic":
        st.info("Using the built-in rules: free and fast, but a fixed sequence of ideas.")
    elif kind == "claude":
        st.info("Each round is one paid call to Claude Opus.")
    if st.button("Start improving", type="primary", key="improve"):
        run_improve(kind, label, model, plan, version,
                    LoopConfig(target_score=target_score, max_rounds=max_rounds,
                               patience=patience, use_shap=use_shap))
    if "improvement" in ss:
        st.divider()
        show_improvement(ss.improvement, history)

with tab_scan:
    st.write("Checks run by plain code before the brain sees the data. "
             "'drop' means the column must be dropped unless the agent explains why not.")
    if result.scan:
        st.dataframe(pd.DataFrame(result.scan).rename(columns=str.title), hide_index=True)
    else:
        st.success("No identifiers, constants or leaking columns found.")

with tab_results:
    naive = ss.naive_scores
    st.write(f"Quick check with a simple linear model, 5-fold cross-validation on the training "
             f"data, scored by **{metric}** (1.0 is perfect).")
    a, b = st.columns(2)
    a.metric("No preparation", f"{naive['cv']:.3f}")
    b.metric("With this plan", f"{scores['cv']:.3f}", f"{scores['cv'] - naive['cv']:+.3f}")
    st.bar_chart(pd.DataFrame({"Score": [naive["cv"], scores["cv"]]},
                              index=["No preparation", "With this plan"]))
    if naive["cv"] - scores["cv"] > 0.1:
        st.warning("The unprepared data scores much higher. That is usually a sign of leakage, "
                   "where a column gives away the answer. The lower score is the honest one.")
    elif scores["train"] - scores["cv"] > 0.15:
        st.warning("The model does far better on its own training data than on unseen data, "
                   "which suggests overfitting.")
    st.caption(f"Spread between folds: plan {scores['std']:.3f}, unprepared {naive['std']:.3f}. "
               "A final test set is held back and not used here.")

with tab_data:
    st.subheader("First rows")
    st.dataframe(train.head(20))
    prof = pd.DataFrame(tools.profile(X)["columns"]).T[["kind", "dtype", "missing", "unique"]]
    st.subheader("Columns")
    st.dataframe(prof.astype({"missing": float}).style.format({"missing": "{:.1%}"}))
    left, right = st.columns(2)
    with left:
        st.subheader("Missing values")
        miss = prof["missing"].astype(float)
        if (miss > 0).any():
            st.bar_chart(miss[miss > 0])
        else:
            st.write("None missing.")
    with right:
        st.subheader("Target")
        if ss.task == "classification":
            st.bar_chart(y.value_counts())
        else:
            counts = pd.cut(y, 15).value_counts().sort_index()
            counts.index = counts.index.astype(str)
            st.bar_chart(counts)

with tab_hist:
    st.write("Every version of the plan from this run, so you can compare.")
    st.dataframe(pd.DataFrame([{
        "Version": h["version"], "Brain": h["brain"], "Your feedback": h["feedback"] or "(first plan)",
        "Attempts": h["result"].attempts, "Dropped": len(h["result"].plan["drop_columns"]),
        "New features": len(h["result"].plan["features"]), f"Score ({metric})": round(h["scores"]["cv"], 3),
        "Seconds": round(h["seconds"])} for h in history]), hide_index=True)
