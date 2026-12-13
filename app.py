"""
PennDOT DVS simulator - interactive app
=======================================

Wraps the Step 3 / Step 7 code from PennDOT_DVS_simulation_code.zip so every
input can be changed and the models re-run from a browser:

  * Queue simulation   step3/queue_simulation.py   (SimPy, as-is vs AI pre-check)
  * Complaint routing  step3/complaint_classifier.py (scikit-learn)
  * Bias check         step3/bias_check.py

The original modules are imported and called unchanged; this file only adds
inputs, caching and charts. All data is the synthetic Step 2 data.

Run:  ./run_app.sh      (or: .venv/bin/streamlit run app.py)
"""

import os
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "step3"))

import queue_simulation as qs          # noqa: E402
import complaint_classifier as cc      # noqa: E402
import bias_check as bc                # noqa: E402

st.set_page_config(page_title="PennDOT DVS Simulator", layout="wide")

# ---------------------------------------------------------------- palette
AS_IS = "#8a96a3"      # neutral baseline
TO_BE = "#257de0"      # categorical slot 1 (blue)
GOAL = "#c0392b"
SCEN_COLORS = alt.Scale(domain=["As-is", "To-be (AI pre-check)"], range=[AS_IS, TO_BE])
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

PRESETS = {
    # Expected = the module defaults; Best / Worst = the Step 5 scenarios in queue_simulation.main()
    "Expected": dict(windows=5, real_id_share=1.0, problem_rate=qs.PROBLEM_RATE_AS_IS,
                     adoption=qs.PRECHECK_ADOPTION, auto_share=qs.AUTO_APPROVE_SHARE,
                     caught=round(1 - qs.PROBLEM_RATE_WITH_CHECK / qs.PROBLEM_RATE_AS_IS, 2)),
    "Best": dict(windows=5, real_id_share=1.0, problem_rate=0.15, adoption=0.60, auto_share=0.70, caught=0.80),
    "Worst": dict(windows=6, real_id_share=0.5, problem_rate=0.05, adoption=0.20, auto_share=0.38, caught=0.40),
}


# ================================================================ queue model
@st.cache_resource(show_spinner="Loading synthetic counter visits...")
def load_visits():
    return qs.load()


def run_period(df, windows, rng):
    """Same loop and metrics as qs.run_year, but also returns every wait (with its month)."""
    waits_all, months, overtime, queue_at_close, served = [], [], [], [], 0
    for day, g in df.groupby("day"):
        g = g[rng.random(len(g)) < qs.CENTER_SHARE].sort_values("arrive_min")
        if g.empty:
            continue
        w, ot = qs.simulate_day(g.arrive_min.to_numpy(), g.service_minutes.to_numpy(), windows)
        waits_all.append(w)
        months.append(np.full(len(w), pd.Timestamp(day).month))
        overtime.append(ot)
        start = g.arrive_min.to_numpy() + w
        queue_at_close.append(int(((g.arrive_min.to_numpy() <= qs.CLOSE_MIN) & (start > qs.CLOSE_MIN)).sum()))
        served += len(g)
    w = np.concatenate(waits_all)
    metrics = {
        "customers_per_center_year": served,
        "avg_wait_min": w.mean(),
        "p90_wait_min": np.percentile(w, 90),
        "share_within_30_min": (w <= qs.TARGET_WAIT).mean(),
        "share_over_60_min": (w > 60).mean(),
        "avg_overtime_min_per_day": np.mean(overtime),
        "days_with_overtime": int(np.sum(np.array(overtime) > 0)),
        "avg_customers_waiting_at_close": np.mean(queue_at_close),
    }
    return metrics, w, np.concatenate(months)


@st.cache_data(show_spinner=False, max_entries=64)
def simulate(windows, month, reps, real_id_share, problem_rate, adoption, auto_share, caught):
    df = load_visits()
    rows, waits, effects = [], {"As-is": [], "To-be (AI pre-check)": []}, []
    for rep in range(reps):
        base = qs.adjust_as_is(df, np.random.default_rng(300 + rep), real_id_share, problem_rate)
        tb, prevented = qs.apply_to_be(base, np.random.default_rng(400 + rep), adoption, auto_share, caught)
        effects.append({
            "visits_avoided": (len(base) - len(tb)) / qs.SAMPLE_SCALE,
            "hours_saved": (base.service_minutes.sum() - tb.service_minutes.sum()) / qs.SAMPLE_SCALE / 60,
            "problems_caught": prevented / qs.SAMPLE_SCALE,
        })
        for name, data in [("As-is", base), ("To-be (AI pre-check)", tb)]:
            if month:
                data = data[pd.to_datetime(data.day).dt.month == month]
            m, w, mo = run_period(data, windows, np.random.default_rng(500 + rep))
            rows.append({"scenario": name, "replication": rep + 1, **m})
            waits[name].append(pd.DataFrame({"wait": w, "month": mo}))
    res = pd.DataFrame(rows)
    waits = {k: pd.concat(v, ignore_index=True) for k, v in waits.items()}
    return res, waits, pd.DataFrame(effects).mean()


@st.cache_data(show_spinner=False)
def calibrate(window_list):
    df = load_visits()
    return pd.DataFrame([{"windows": w, **qs.run_year(df, w, np.random.default_rng(1))} for w in window_list])


def apply_preset():
    for k, v in PRESETS[st.session_state.preset].items():
        st.session_state[k] = v


# ================================================================ classifier
@st.cache_resource(show_spinner="Training the complaint classifier...")
def classifier_standard():
    df = pd.read_csv(cc.DATA)
    tr, te = cc.train_test_split(df, test_size=0.2, stratify=df.category, random_state=cc.SEED)
    clf = cc.model().fit(tr.complaint_text, tr.category)
    proba = clf.predict_proba(te.complaint_text)
    te = te.assign(predicted=clf.classes_[proba.argmax(1)], confidence=proba.max(1))
    te["correct"] = te.predicted == te.category
    return df, clf, te


@st.cache_resource(show_spinner="Running the unseen-wording test (4 folds)...")
def classifier_unseen():
    df = pd.read_csv(cc.DATA)
    parts = []
    for fold in range(4):
        m = df.issue_phrase_id % 4 == fold
        c2 = cc.model().fit(df.loc[~m, "complaint_text"], df.loc[~m, "category"])
        pr = c2.predict_proba(df.loc[m, "complaint_text"])
        parts.append(df[m].assign(fold=fold, predicted=c2.classes_[pr.argmax(1)], confidence=pr.max(1)))
    un = pd.concat(parts)
    un["correct"] = un.predicted == un.category
    return un


def routing_summary(t, threshold):
    auto = t.confidence >= threshold
    return {
        "accuracy": t.correct.mean(),
        "macro_f1": cc.f1_score(t.category, t.predicted, average="macro"),
        "share_auto": auto.mean(),
        "auto_accuracy": t.correct[auto].mean() if auto.any() else np.nan,
        "to_person": int((~auto).sum()),
        "n": len(t),
    }


@st.cache_data(show_spinner="Running significance tests (permutation, 2,000 draws per group type)...")
def bias_tables(threshold, which):
    if which == "Standard test":
        t = classifier_standard()[2].copy()
    else:
        t = classifier_unseen().copy()
    t["to_person"] = t.confidence < threshold
    return bc.group_table(t, which)


@st.cache_data(show_spinner="Rewriting complaints and re-classifying...")
def rewrite_test(threshold):
    _, clf, te = classifier_standard()
    rng = np.random.default_rng(bc.SEED)
    base = te[te.writing_style == "Standard"].copy()
    out = []
    for name, f in {"Short / informal": lambda t: bc.gen.informalize(rng, t),
                    "Non-native English": lambda t: bc.gen.non_native(rng, t)}.items():
        rewritten = base.complaint_text.map(f)
        p2 = clf.predict_proba(rewritten)
        pred2 = clf.classes_[p2.argmax(1)]
        out.append({"Rewritten as": name, "Complaints": len(base),
                    "Text actually changed": (rewritten != base.complaint_text).mean(),
                    "Category flipped": (pred2 != base.predicted).mean(),
                    "Accuracy, original": base.correct.mean(),
                    "Accuracy, rewritten": (pred2 == base.category).mean(),
                    "Sent to person, original": (base.confidence < threshold).mean(),
                    "Sent to person, rewritten": (p2.max(1) < threshold).mean()})
    return pd.DataFrame(out)


# ================================================================ helpers
def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def cdf_frame(waits, max_min=120, points=300):
    qs_ = np.linspace(0, 1, points)
    rows = []
    for name, w in waits.items():
        vals = np.quantile(w.wait.to_numpy(), qs_)
        keep = vals <= max_min
        rows.append(pd.DataFrame({"scenario": name, "minutes": vals[keep], "share": qs_[keep]}))
    return pd.concat(rows)


# ================================================================ layout
st.title("PennDOT DVS simulator")
st.caption("Interactive version of the Step 3 queue simulation, complaint classifier and Step 7 bias check. "
           "All records are synthetic (Step 2 data, 5% sample of 2025). The original Python is run unchanged; "
           "change the inputs and the models re-run.")

tab_q, tab_c, tab_b, tab_d = st.tabs(["Queue simulation", "Complaint classifier", "Bias check", "Data & assumptions"])

# ---------------------------------------------------------------- sidebar (queue inputs)
if "windows" not in st.session_state:
    st.session_state.preset = "Expected"
    apply_preset()

with st.sidebar:
    st.header("Queue simulation inputs")
    st.selectbox("Start from a scenario", list(PRESETS), key="preset", on_change=apply_preset,
                 help="Expected = the Step 3 inputs. Best and Worst = the Step 5 re-runs.")
    with st.form("inputs"):
        st.markdown("**Center**")
        st.slider("Examiner windows", 3, 8, key="windows",
                  help="ASSUMPTION. 5 windows gives ~82% within 30 min, 6 gives ~96% (PennDOT's official result is 90%).")
        period = st.selectbox("Period", ["Full year 2025"] + [f"{m} 2025" for m in MONTHS], index=0,
                              help="April is the REAL ID rush before May 7 enforcement.")
        reps = st.slider("Replications", 1, 5, 3, help="Different random thinnings of the year; results are averaged. Step 3 used 5.")
        st.markdown("**As-is demand**")
        st.slider("REAL ID volume (share of baseline)", 0.3, 1.0, step=0.05, key="real_id_share",
                  help="Worst case halves REAL ID volume.")
        st.slider("REAL ID document problem rate (as-is)", 0.02, 0.25, step=0.01, key="problem_rate",
                  help="ASSUMPTION, 10% in the cost model. Each problem causes a repeat visit.")
        st.markdown("**AI document pre-check**")
        st.slider("Applicants who use the pre-check", 0.0, 1.0, step=0.05, key="adoption",
                  help="BENCHMARK California ~40%.")
        st.slider("Documents approved automatically", 0.0, 1.0, step=0.01, key="auto_share",
                  help="BENCHMARK California ~55%. Saves 30 sec of counter review per approved document.")
        st.slider("Document problems caught before the visit", 0.0, 1.0, step=0.05, key="caught",
                  help="BENCHMARK New York: 97% one visit, i.e. 1 - 3%/10% = 70% of problems caught.")
        st.form_submit_button("Run simulation", type="primary", use_container_width=True)
    st.caption("Each replication simulates every open day at one average center (~0.5 s per year).")

month = 0 if period.startswith("Full") else MONTHS.index(period[:3]) + 1
params = dict(windows=st.session_state.windows, month=month, reps=reps,
              real_id_share=st.session_state.real_id_share, problem_rate=st.session_state.problem_rate,
              adoption=st.session_state.adoption, auto_share=st.session_state.auto_share,
              caught=st.session_state.caught)

# ---------------------------------------------------------------- queue tab
with tab_q:
    with st.spinner(f"Simulating {period} at one center, {reps} replication(s) x 2 scenarios..."):
        res, waits, effects = simulate(**params)
    mean = res.drop(columns="replication").groupby("scenario", sort=False).mean()
    a, b = mean.loc["As-is"], mean.loc["To-be (AI pre-check)"]

    st.subheader(f"One average center, {period}, {params['windows']} windows")
    c = st.columns(5)
    c[0].metric("Average wait, to-be", f"{b.avg_wait_min:.1f} min", f"{b.avg_wait_min - a.avg_wait_min:+.1f} min vs as-is",
                delta_color="inverse")
    c[1].metric("90th-percentile wait", f"{b.p90_wait_min:.1f} min", f"{b.p90_wait_min - a.p90_wait_min:+.1f} min",
                delta_color="inverse")
    c[2].metric("Served within 30 min", pct(b.share_within_30_min),
                f"{(b.share_within_30_min - a.share_within_30_min) * 100:+.1f} pts")
    c[3].metric("Waited over 60 min", pct(b.share_over_60_min),
                f"{(b.share_over_60_min - a.share_over_60_min) * 100:+.1f} pts", delta_color="inverse")
    c[4].metric("Visits at this center", f"{b.customers_per_center_year:,.0f}",
                f"{b.customers_per_center_year - a.customers_per_center_year:+,.0f}", delta_color="off")
    goal_note = "meets" if a.share_within_30_min >= 0.9 else "misses"
    st.caption(f"As-is: {a.avg_wait_min:.1f} min average, {pct(a.share_within_30_min)} within 30 min "
               f"({goal_note} PennDOT's official 90% result). Mean of {reps} replication(s).")

    left, right = st.columns([3, 2])
    with left:
        cdf = cdf_frame(waits)
        base = alt.Chart(cdf).encode(
            x=alt.X("minutes:Q", title="Minutes waited before reaching a window", scale=alt.Scale(domain=[0, 120])),
            y=alt.Y("share:Q", title="Share served within that time", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("scenario:N", scale=SCEN_COLORS, legend=alt.Legend(orient="bottom", title=None)),
        )
        lines = base.mark_line(strokeWidth=2)
        hover = alt.selection_point(fields=["minutes"], nearest=True, on="pointerover", empty=False)
        pts = base.mark_point(size=60, filled=True).encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("scenario:N", title="Scenario"),
                     alt.Tooltip("minutes:Q", title="Wait (min)", format=".1f"),
                     alt.Tooltip("share:Q", title="Served within", format=".1%")],
        ).add_params(hover)
        goal = alt.Chart(cdf).mark_rule(color=GOAL, strokeDash=[4, 3]).encode(x=alt.datum(30))
        goal_lbl = alt.Chart(cdf).mark_text(align="left", color=GOAL, fontSize=11, text="30-minute goal").encode(
            x=alt.datum(31), y=alt.datum(0.04))
        st.markdown("**How long customers wait** (cumulative share served)")
        st.altair_chart((lines + pts + goal + goal_lbl).properties(height=340), use_container_width=True,
                        key=f"cdf-{sorted(params.items())}")

    with right:
        if month == 0:
            by_m = pd.concat([w.assign(scenario=k) for k, w in waits.items()]).groupby(
                ["scenario", "month"]).wait.mean().reset_index()
            by_m["Month"] = by_m.month.map(lambda m: MONTHS[m - 1])
            st.markdown("**Average wait by month**")
            ch = alt.Chart(by_m).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("Month:N", sort=MONTHS, title=None),
                xOffset=alt.XOffset("scenario:N"),
                y=alt.Y("wait:Q", title="Average wait (min)"),
                color=alt.Color("scenario:N", scale=SCEN_COLORS, legend=alt.Legend(orient="bottom", title=None)),
                tooltip=[alt.Tooltip("scenario:N", title="Scenario"), alt.Tooltip("Month:N"),
                         alt.Tooltip("wait:Q", title="Avg wait (min)", format=".1f")],
            ).properties(height=340)
            st.altair_chart(ch, use_container_width=True)
        else:
            st.markdown("**Wait bands**")
            bands = []
            for k, w in waits.items():
                cut = pd.cut(w.wait, [-0.01, 0.01, 15, 30, 60, np.inf],
                             labels=["No wait", "Up to 15", "15-30", "30-60", "Over 60"])
                bands.append(cut.value_counts(normalize=True).rename("share").rename_axis("band").reset_index().assign(scenario=k))
            bands = pd.concat(bands)
            ch = alt.Chart(bands).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("band:N", sort=["No wait", "Up to 15", "15-30", "30-60", "Over 60"], title="Minutes waited"),
                xOffset="scenario:N",
                y=alt.Y("share:Q", axis=alt.Axis(format="%"), title="Share of customers"),
                color=alt.Color("scenario:N", scale=SCEN_COLORS, legend=alt.Legend(orient="bottom", title=None)),
                tooltip=[alt.Tooltip("scenario:N", title="Scenario"), alt.Tooltip("band:N", title="Wait"),
                         alt.Tooltip("share:Q", format=".1%", title="Share")],
            ).properties(height=340)
            st.altair_chart(ch, use_container_width=True)

    st.subheader("Statewide effects of the pre-check (full year, 5% sample x 20)")
    e = st.columns(3)
    e[0].metric("REAL ID document problems caught before the visit", f"{effects.problems_caught:,.0f}")
    e[1].metric("Repeat REAL ID visits avoided", f"{effects.visits_avoided:,.0f}")
    e[2].metric("Counter hours saved", f"{effects.hours_saved:,.0f}")

    labels = {"customers_per_center_year": "Visits at this center", "avg_wait_min": "Average wait (min)",
              "p90_wait_min": "90th-percentile wait (min)", "share_within_30_min": "Served within 30 min",
              "share_over_60_min": "Waited over 60 min", "avg_overtime_min_per_day": "Overtime past 4:30 (min/day)",
              "days_with_overtime": "Days with overtime", "avg_customers_waiting_at_close": "Customers waiting at close"}
    tbl = mean.T.rename(index=labels)
    tbl["Change"] = tbl.iloc[:, 1] - tbl.iloc[:, 0]
    with st.expander("Full results table", expanded=True):
        st.dataframe(tbl.style.format("{:,.3f}"), use_container_width=True)
    with st.expander("Results by replication"):
        st.dataframe(res.rename(columns=labels), use_container_width=True, hide_index=True)
        st.download_button("Download results (CSV)", res.to_csv(index=False), "queue_results.csv", "text/csv")

    with st.expander("Calibration: how many windows match PennDOT's 90% within 30 minutes?"):
        st.write("As-is full year, one replication per window count (same method as `queue_simulation.main()`).")
        if st.button("Run calibration (3 to 8 windows)"):
            cal = calibrate(tuple(range(3, 9)))
            ch = alt.Chart(cal).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), color=AS_IS, strokeWidth=2).encode(
                x=alt.X("windows:O", title="Examiner windows"),
                y=alt.Y("share_within_30_min:Q", axis=alt.Axis(format="%"), title="Served within 30 min",
                        scale=alt.Scale(domain=[0, 1])),
                tooltip=[alt.Tooltip("windows:O"), alt.Tooltip("share_within_30_min:Q", format=".1%", title="Within 30 min"),
                         alt.Tooltip("avg_wait_min:Q", format=".1f", title="Avg wait (min)")])
            target = alt.Chart(cal).mark_rule(color=GOAL, strokeDash=[4, 3]).encode(y=alt.datum(0.9))
            st.altair_chart((ch + target).properties(height=260), use_container_width=True)
            st.dataframe(cal[["windows", "avg_wait_min", "p90_wait_min", "share_within_30_min", "share_over_60_min"]]
                         .style.format({"avg_wait_min": "{:.1f}", "p90_wait_min": "{:.1f}",
                                        "share_within_30_min": "{:.1%}", "share_over_60_min": "{:.1%}"}),
                         hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- classifier tab
with tab_c:
    df_c, clf, te = classifier_standard()
    st.subheader("Complaint routing: TF-IDF + logistic regression, 7 categories")
    thr = st.slider("Confidence threshold: below this, a person routes the complaint", 0.30, 0.95,
                    cc.CONFIDENCE_THRESHOLD, 0.05, key="thr", help="ASSUMPTION, 60% in Step 3. Also used by the Bias check tab.")
    un = classifier_unseen()
    s1, s2 = routing_summary(te, thr), routing_summary(un, thr)

    col1, col2 = st.columns(2)
    for col, s, title, note in [
        (col1, s1, "Test 1: standard 80/20 split", "Test complaints reuse the issue phrases seen in training."),
        (col2, s2, "Test 2: unseen wording", "Train on 9 of 12 phrases per category, test on the other 3 (4 folds). Closer to real complaints."),
    ]:
        with col:
            st.markdown(f"**{title}**")
            st.caption(note)
            m = st.columns(4)
            m[0].metric("Accuracy", pct(s["accuracy"]))
            m[1].metric("Macro F1", f"{s['macro_f1']:.2f}")
            m[2].metric("Auto-routed", pct(s["share_auto"]))
            m[3].metric("Auto-routed correct", "n/a" if np.isnan(s["auto_accuracy"]) else pct(s["auto_accuracy"]))
            st.caption(f"{s['to_person']:,} of {s['n']:,} complaints sent to a person at {thr:.0%}.")
    if s2["share_auto"] > 0 and s2["auto_accuracy"] < 0.5:
        st.warning("On unseen wording, the complaints the model is confident about are mostly wrong. "
                   "This is the main risk carried into Step 7.")

    st.markdown("---")
    tryc, cmc = st.columns([2, 3])
    with tryc:
        st.markdown("**Try a complaint**")
        if "complaint" not in st.session_state:
            st.session_state.complaint = ("I waited three hours at the license center and then was told my "
                                          "birth certificate was not certified so I need to come back for REAL ID.")
        if st.button("Load a random test complaint"):
            st.session_state.complaint = te.sample(1).complaint_text.iloc[0]
        text = st.text_area("Complaint text", key="complaint", height=140)
        if text.strip():
            p = clf.predict_proba([text])[0]
            order = np.argsort(p)[::-1]
            top = clf.classes_[order[0]]
            if p[order[0]] >= thr:
                st.success(f"Routed automatically to **{top}** ({p[order[0]]:.0%} confident)")
            else:
                st.warning(f"Sent to a person: best guess **{top}** at only {p[order[0]]:.0%} (below {thr:.0%})")
            probs = pd.DataFrame({"category": clf.classes_, "probability": p})
            ch = alt.Chart(probs).mark_bar(color=TO_BE, cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
                y=alt.Y("category:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                x=alt.X("probability:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="Probability"),
                tooltip=[alt.Tooltip("category:N", title="Category"), alt.Tooltip("probability:Q", format=".1%")])
            rule = alt.Chart(probs).mark_rule(color=GOAL, strokeDash=[4, 3]).encode(x=alt.datum(thr))
            st.altair_chart((ch + rule).properties(height=230), use_container_width=True,
                            key=f"probs-{hash(text)}-{thr}")
    with cmc:
        which = st.radio("Confusion matrix for", ["Standard test", "Unseen wording"], horizontal=True)
        t = te if which == "Standard test" else un
        labels_c = sorted(df_c.category.unique())
        cm = pd.crosstab(t.category, t.predicted).reindex(index=labels_c, columns=labels_c, fill_value=0)
        long = cm.stack().rename("n").reset_index()
        long.columns = ["True", "Predicted", "n"]
        long["row_share"] = long.n / long.groupby("True").n.transform("sum")
        heat = alt.Chart(long).mark_rect(stroke="white", strokeWidth=2).encode(
            x=alt.X("Predicted:N", sort=labels_c, axis=alt.Axis(labelAngle=-35, labelLimit=180, labelOverlap=False)),
            y=alt.Y("True:N", sort=labels_c, axis=alt.Axis(labelLimit=200)),
            color=alt.Color("row_share:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), legend=None),
            tooltip=["True", "Predicted", alt.Tooltip("n:Q", title="Complaints"),
                     alt.Tooltip("row_share:Q", format=".1%", title="Share of true category")])
        txt = alt.Chart(long[long.n > 0]).mark_text(fontSize=11).encode(
            x=alt.X("Predicted:N", sort=labels_c), y=alt.Y("True:N", sort=labels_c), text="n:Q",
            color=alt.condition("datum.row_share > 0.6", alt.value("white"), alt.value("#222222")))
        st.altair_chart((heat + txt).properties(height=420), use_container_width=True, key=f"cm-{which}")

# ---------------------------------------------------------------- bias tab
with tab_b:
    thr = st.session_state.get("thr", cc.CONFIDENCE_THRESHOLD)
    st.subheader("Step 7 bias check")
    st.caption(f"Uses the confidence threshold from the Complaint classifier tab ({thr:.0%}). "
               "Flag rule (ASSUMPTION): accuracy below 95% of the best group, or sent to a person at more than "
               "1.25x the lowest group. Flags need a significance test; the permutation p-value is the one to trust for small groups.")
    bcol1, bcol2 = st.columns(2)
    test = bcol1.radio("Test set", ["Standard test", "Unseen wording"], horizontal=True)
    gtype = bcol2.radio("Group by", ["writing_style", "age_group", "preferred_language"], horizontal=True,
                        format_func=lambda s: s.replace("_", " ").capitalize())
    g = bias_tables(thr, test)
    sub = g[g.group_type == gtype].copy()
    p_chi, p_perm = sub.chi_square_p.iloc[0], sub.permutation_p.iloc[0]
    verdict = "no statistically significant difference" if p_perm >= 0.05 else "a statistically significant difference"
    st.markdown(f"**{gtype.replace('_', ' ').capitalize()}:** {verdict} in accuracy "
                f"(chi-square p = {p_chi:.2f}, permutation p = {p_perm:.2f}).")
    dots = alt.Chart(sub).mark_point(filled=True, size=90, color=TO_BE).encode(
        y=alt.Y("group:N", title=None, sort=None),
        x=alt.X("accuracy:Q", axis=alt.Axis(format="%"), title="Accuracy (95% Wilson CI)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("group:N"), alt.Tooltip("n:Q"), alt.Tooltip("accuracy:Q", format=".1%"),
                 alt.Tooltip("ci_low:Q", format=".1%", title="CI low"), alt.Tooltip("ci_high:Q", format=".1%", title="CI high"),
                 alt.Tooltip("sent_to_person:Q", format=".1%", title="Sent to person"), alt.Tooltip("flag:N")])
    bars = alt.Chart(sub).mark_rule(color=TO_BE, strokeWidth=2).encode(
        y=alt.Y("group:N", sort=None), x="ci_low:Q", x2="ci_high:Q")
    st.altair_chart((bars + dots).properties(height=max(140, 50 * len(sub))), use_container_width=True,
                    key=f"bias-{test}-{gtype}-{thr}")
    st.dataframe(sub.drop(columns=["test", "group_type"]).style.format(
        {"accuracy": "{:.1%}", "ci_low": "{:.1%}", "ci_high": "{:.1%}", "sent_to_person": "{:.1%}",
         "chi_square_p": "{:.3f}", "permutation_p": "{:.3f}"}), hide_index=True, use_container_width=True)

    st.markdown("**Same complaint, different style**: standard-English test complaints rewritten with the Step 2 rules. "
                "A fair model should not change its answer.")
    rw = rewrite_test(thr)
    st.dataframe(rw.style.format({c: "{:.1%}" for c in rw.columns if c not in ("Rewritten as", "Complaints")}),
                 hide_index=True, use_container_width=True)
    st.info("Limits: the complaint text is synthetic and all in English, and preferred language was assigned at random. "
            "This shows the method works; it cannot prove the model is fair on real PennDOT complaints.")

# ---------------------------------------------------------------- data tab
with tab_d:
    st.subheader("Synthetic data (Step 2)")
    val = pd.read_csv(os.path.join(HERE, "step2", "data", "validation_report.csv"))
    st.markdown("**Does the synthetic data match the cost-model baseline?**")
    st.dataframe(val, hide_index=True, use_container_width=True)
    vis = load_visits()
    st.markdown(f"**Counter visits**: {len(vis):,} rows (5% sample of 2025, all 76 centers)")
    st.dataframe(vis.drop(columns=["customer_name", "date_of_birth", "zip_code", "day", "arrive_min"]).head(200),
                 hide_index=True, use_container_width=True)
    st.markdown(f"**Complaints**: {len(df_c):,} labelled synthetic complaints")
    st.dataframe(df_c.head(200), hide_index=True, use_container_width=True)
    for title, path in [("Step 2 README (data sources and labels)", "step2/README.md"),
                        ("Step 3 README (to-be design and original results)", "step3/README.md"),
                        ("Step 7 README (bias check)", "step3/README_step7_bias_check.md")]:
        with st.expander(title):
            st.markdown(open(os.path.join(HERE, path)).read())
