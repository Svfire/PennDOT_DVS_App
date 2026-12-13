"""
PennDOT DVS - Step 3a: discrete-event simulation of a driver license center (SimPy)
===================================================================================

Compares queue times BEFORE (as-is) and AFTER (to-be) adding an AI document
pre-check that REAL ID applicants use before their visit.

Input: data/counter_transactions.csv from Step 2 (5% sample of 2025, all 76 centers).
A 5% sample of 76 centers holds the visits of 3.8 average centers, so each day's
records are thinned to 1/3.8 to give the arrivals of ONE average center.

Labels follow the cost model:
  OFFICIAL / BENCHMARK (other state's official figure) / CALCULATED / ASSUMPTION

To-be changes (applied only to REAL ID applicants who use the pre-check):
  PRECHECK_ADOPTION        0.40  BENCHMARK  California: ~40% of REAL ID applicants uploaded documents first
  AUTO_APPROVE_SHARE       0.55  BENCHMARK  California: ~55% of uploaded documents approved automatically
  PROBLEM_RATE_WITH_CHECK  0.03  BENCHMARK  New York: 97% of pre-screened customers finished in one visit
  Doc review at counter: 4 documents x 0.5 min = 2.0 min (OFFICIAL doc list x BENCHMARK California)

Calibration:
  Lunch: staggered 30-minute breaks, one window closed at a time, 11:00-13:30 (ASSUMPTION).
  WINDOWS (examiner windows serving customers) is an ASSUMPTION, chosen so the
  as-is year comes close to PennDOT's OFFICIAL result of 90% of customers served
  within 30 minutes. The script prints the calibration table.

Run: python queue_simulation.py
"""

import os
import numpy as np
import pandas as pd
import simpy

DATA = os.path.join(os.path.dirname(__file__), "..", "step2", "data", "counter_transactions.csv")
OUT = os.path.join(os.path.dirname(__file__), "results")

SAMPLE_SCALE = 0.05          # Step 2 default
N_CENTERS = 76               # OFFICIAL
CENTER_SHARE = 1 / (N_CENTERS * SAMPLE_SCALE)   # CALCULATED: 1 / 3.8

OPEN_MIN = 8.5 * 60          # ASSUMPTION: doors open 8:30
LAST_ARRIVAL_MIN = 16.25 * 60  # ASSUMPTION: last customer in at 4:15
CLOSE_MIN = 16.5 * 60        # ASSUMPTION: scheduled end of counter shift 4:30
TARGET_WAIT = 30             # OFFICIAL PennDOT service goal (minutes)

PRECHECK_ADOPTION = 0.40
AUTO_APPROVE_SHARE = 0.55
PROBLEM_RATE_AS_IS = 0.10    # ASSUMPTION (same as cost model)
PROBLEM_RATE_WITH_CHECK = 0.03
DOC_REVIEW_MIN = 4 * 0.5

# ASSUMPTION: staggered 30-minute lunches, one window closed at a time, 11:00-13:30
BREAK_STARTS = [11 * 60, 11.5 * 60, 12 * 60, 12.5 * 60, 13 * 60]
BREAK_MIN = 30

N_REPLICATIONS = 5           # different random thinnings of the year


def load():
    df = pd.read_csv(DATA, parse_dates=["arrival_time"])
    df["day"] = df.arrival_time.dt.date
    df["arrive_min"] = df.arrival_time.dt.hour * 60 + df.arrival_time.dt.minute + df.arrival_time.dt.second / 60
    return df


def adjust_as_is(df, rng, real_id_share=1.0, problem_rate=PROBLEM_RATE_AS_IS):
    """Step 5 scenarios: change REAL ID volume and the as-is document problem rate."""
    d = df.copy()
    if real_id_share < 1:
        drop = (d.visit_type == "REAL ID") & (rng.random(len(d)) > real_id_share)
        gone = set(d.loc[drop, "transaction_id"])
        d = d[~drop & ~d.linked_transaction_id.isin(gone)]
    if problem_rate < PROBLEM_RATE_AS_IS:
        fix = d.document_problem & (rng.random(len(d)) > problem_rate / PROBLEM_RATE_AS_IS)
        gone = set(d.loc[fix, "transaction_id"])
        d.loc[fix, "document_problem"] = False
        d = d[~d.linked_transaction_id.isin(gone)]
    elif problem_rate > PROBLEM_RATE_AS_IS:
        days = sorted(d.day.unique())
        pos = {day: i for i, day in enumerate(days)}
        extra = ((d.visit_type == "REAL ID") & ~d.document_problem
                 & (rng.random(len(d)) < (problem_rate - PROBLEM_RATE_AS_IS) / (1 - PROBLEM_RATE_AS_IS)))
        d.loc[extra, "document_problem"] = True
        first = d[extra]
        mu = np.log(6.27) - 0.5 ** 2 / 2
        new_days = [days[(pos[x] + int(g)) % len(days)] for x, g in zip(first.day, rng.integers(7, 46, len(first)))]
        rep = pd.DataFrame({
            "transaction_id": [f"X{i:08d}" for i in range(len(first))],
            "visit_type": "REAL ID repeat", "document_problem": False,
            "linked_transaction_id": first.transaction_id.to_numpy(),
            "day": new_days, "arrive_min": rng.choice(d.arrive_min.to_numpy(), len(first)),
            "service_minutes": rng.lognormal(mu, 0.5, len(first)),
        })
        d = pd.concat([d, rep], ignore_index=True)
    return d


def apply_to_be(df, rng, adoption=PRECHECK_ADOPTION, auto_share=AUTO_APPROVE_SHARE,
                caught=1 - PROBLEM_RATE_WITH_CHECK / PROBLEM_RATE_AS_IS):
    """Return a copy of the year's visits after the AI pre-check is introduced."""
    d = df.copy()
    rid = d.visit_type == "REAL ID"
    uses = rid & (rng.random(len(d)) < adoption)
    d["used_precheck"] = uses
    # documents the AI approves before the visit no longer need counter review
    d.loc[uses, "service_minutes"] = (d.loc[uses, "service_minutes"]
                                      - DOC_REVIEW_MIN * auto_share).clip(lower=1.0)
    # problems caught before the visit: the share of problem cases prevented is
    # 1 - 3%/10% = 70%; their repeat visits disappear, and the customer is not
    # turned away at the counter
    prevented = uses & d.document_problem & (rng.random(len(d)) < caught)
    d.loc[prevented, "document_problem"] = False
    removed_ids = set(d.loc[prevented, "transaction_id"])
    d = d[~d.linked_transaction_id.isin(removed_ids)]
    return d, int(prevented.sum())


def simulate_day(arrivals, service, windows):
    """One day at one center. Returns waits (min) and minutes past the scheduled close."""
    env = simpy.Environment(initial_time=OPEN_MIN)
    counter = simpy.PriorityResource(env, capacity=windows)
    waits, last_done = [], [OPEN_MIN]

    def lunch(start):
        # the examiner finishes the current customer, then the window closes for 30 min
        yield env.timeout(start - env.now)
        with counter.request(priority=0) as req:
            yield req
            yield env.timeout(BREAK_MIN)

    for b in BREAK_STARTS[:windows]:
        env.process(lunch(b))

    def customer(arrive, svc):
        yield env.timeout(arrive - env.now)
        with counter.request(priority=1) as req:
            yield req
            waits.append(env.now - arrive)
            yield env.timeout(svc)
            last_done[0] = max(last_done[0], env.now)

    for a, s in zip(arrivals, service):
        env.process(customer(a, s))
    env.run()
    return np.array(waits), max(0.0, last_done[0] - CLOSE_MIN)


def run_year(df, windows, rng):
    waits_all, overtime, queue_at_close, served = [], [], [], 0
    for day, g in df.groupby("day"):
        g = g[rng.random(len(g)) < CENTER_SHARE].sort_values("arrive_min")
        if g.empty:
            continue
        w, ot = simulate_day(g.arrive_min.to_numpy(), g.service_minutes.to_numpy(), windows)
        waits_all.append(w)
        overtime.append(ot)
        # backlog: customers who arrived but were still waiting at the scheduled close
        start = g.arrive_min.to_numpy() + w
        queue_at_close.append(int(((g.arrive_min.to_numpy() <= CLOSE_MIN) & (start > CLOSE_MIN)).sum()))
        served += len(g)
    w = np.concatenate(waits_all)
    return {
        "customers_per_center_year": served,
        "avg_wait_min": w.mean(),
        "p90_wait_min": np.percentile(w, 90),
        "share_within_30_min": (w <= TARGET_WAIT).mean(),
        "share_over_60_min": (w > 60).mean(),
        "avg_overtime_min_per_day": np.mean(overtime),
        "days_with_overtime": int(np.sum(np.array(overtime) > 0)),
        "avg_customers_waiting_at_close": np.mean(queue_at_close),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load()
    print(f"Loaded {len(df):,} synthetic visits ({df.day.nunique()} open days)")

    # ---- calibration (as-is only) ----
    calib = []
    for windows in [3, 4, 5, 6]:
        r = run_year(df, windows, np.random.default_rng(1))
        calib.append({"windows": windows, **r})
    calib = pd.DataFrame(calib)
    print("\nCalibration (as-is). Target: about 90% within 30 minutes (OFFICIAL)")
    print(calib[["windows", "avg_wait_min", "share_within_30_min", "p90_wait_min"]].round(3).to_string(index=False))
    # The official 90% falls between two whole numbers of windows, so both are
    # run: the busier one (below the goal) and the quieter one (above it).
    below = calib[calib.share_within_30_min < 0.90].windows.max()
    above = calib[calib.share_within_30_min >= 0.90].windows.min()
    window_options = [int(below), int(above)]
    print(f"90% falls between {below} and {above} windows; both are compared")
    calib.to_csv(os.path.join(OUT, "calibration.csv"), index=False)

    # ---- as-is vs to-be, several replications ----
    rows, prevented_total = [], []
    for rep in range(N_REPLICATIONS):
        rng = np.random.default_rng(100 + rep)
        to_be, prevented = apply_to_be(df, rng)
        prevented_total.append(prevented)
        for windows in window_options:
            for name, data in [("As-is", df), ("To-be (AI pre-check)", to_be)]:
                r = run_year(data, windows, np.random.default_rng(1000 + rep))
                rows.append({"windows": windows, "scenario": name, "replication": rep, **r})
    res = pd.DataFrame(rows)
    parts = []
    for windows in window_options:
        s = res[res.windows == windows].drop(columns=["replication", "windows"]).groupby("scenario", sort=False).mean()
        s.loc["Change"] = s.iloc[1] - s.iloc[0]
        s.index = [f"{windows} windows: {i}" for i in s.index]
        parts.append(s)
    summary = pd.concat(parts)
    windows = window_options[0]  # chart uses the busier case

    # peak month (April 2025, REAL ID rush before May 7 enforcement)
    peak = []
    for rep in range(N_REPLICATIONS):
        to_be, _ = apply_to_be(df, np.random.default_rng(100 + rep))
        for name, data in [("As-is", df), ("To-be (AI pre-check)", to_be)]:
            d = data[pd.to_datetime(data.day).dt.month == 4]
            peak.append({"scenario": name, **run_year(d, windows, np.random.default_rng(2000 + rep))})
    peak = pd.DataFrame(peak).groupby("scenario", sort=False).mean()
    peak.loc["Change"] = peak.iloc[1] - peak.iloc[0]
    peak.to_csv(os.path.join(OUT, "queue_summary_april_peak.csv"))
    res.to_csv(os.path.join(OUT, "queue_results_by_replication.csv"), index=False)
    summary.to_csv(os.path.join(OUT, "queue_summary.csv"))

    # Step 5 scenarios: re-run with each case's inputs so the wait change matches them
    scenarios = {
        "Best":  dict(windows=window_options[0], real_id_share=1.0, problem_rate=0.15, adoption=0.60, auto_share=0.70, caught=0.80),
        "Worst": dict(windows=window_options[1], real_id_share=0.5, problem_rate=0.05, adoption=0.20, auto_share=0.38, caught=0.40),
    }
    srows = []
    for name, sc in scenarios.items():
        for rep in range(N_REPLICATIONS):
            base = adjust_as_is(df, np.random.default_rng(300 + rep), sc["real_id_share"], sc["problem_rate"])
            tb, _ = apply_to_be(base, np.random.default_rng(400 + rep), sc["adoption"], sc["auto_share"], sc["caught"])
            a = run_year(base, sc["windows"], np.random.default_rng(500 + rep))
            b = run_year(tb, sc["windows"], np.random.default_rng(500 + rep))
            srows.append({"scenario": name, "windows": sc["windows"], "as_is_avg_wait": a["avg_wait_min"],
                          "to_be_avg_wait": b["avg_wait_min"],
                          "wait_reduction": a["avg_wait_min"] - b["avg_wait_min"]})
    scen = pd.DataFrame(srows).groupby("scenario", sort=False).mean()
    scen.to_csv(os.path.join(OUT, "queue_scenarios.csv"))

    # visit-level effects (whole state, scaled back up from the 5% sample)
    removed, saved = [], []
    for rep in range(N_REPLICATIONS):
        tb, _ = apply_to_be(df, np.random.default_rng(100 + rep))
        removed.append(len(df) - len(tb))
        saved.append(df.service_minutes.sum() - tb.service_minutes.sum())
    visits_removed, min_saved = np.mean(removed), np.mean(saved)
    statewide = pd.DataFrame([
        ("Repeat REAL ID visits avoided per year (statewide)", visits_removed / SAMPLE_SCALE),
        ("Counter minutes saved per year (statewide)", min_saved / SAMPLE_SCALE),
        ("Counter hours saved per year (statewide)", min_saved / SAMPLE_SCALE / 60),
        ("REAL ID document problems caught before the visit (statewide)", np.mean(prevented_total) / SAMPLE_SCALE),
    ], columns=["measure", "value"])
    statewide.to_csv(os.path.join(OUT, "statewide_effects.csv"), index=False)

    pd.set_option("display.width", 160)
    print(f"\nOne average center, mean of {N_REPLICATIONS} replications")
    print(summary.round(3).T.to_string())
    print(f"\nPeak month (April 2025), {windows} windows")
    print(peak.round(3).T.to_string())
    print("\nStep 5 scenarios (each re-run with its own inputs)")
    print(scen.round(3).to_string())
    print("\nStatewide effects (5% sample x 20)")
    print(statewide.round(0).to_string(index=False))

    # ---- chart: wait-time distribution on the busiest month ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    april = df[pd.to_datetime(df.day).dt.month == 4]
    april_tb, _ = apply_to_be(april, np.random.default_rng(100))
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for label, d, color in [("As-is", april, "#8a96a3"), ("To-be (AI pre-check)", april_tb, "#2a6fdb")]:
        waits = []
        rng = np.random.default_rng(7)
        for _, g in d.groupby("day"):
            g = g[rng.random(len(g)) < CENTER_SHARE].sort_values("arrive_min")
            if len(g):
                waits.append(simulate_day(g.arrive_min.to_numpy(), g.service_minutes.to_numpy(), windows)[0])
        w = np.sort(np.concatenate(waits))
        ax.plot(w, np.arange(1, len(w) + 1) / len(w), color=color, lw=2,
                label=f"{label}: avg {w.mean():.1f} min, {np.mean(w <= 30):.0%} within 30")
    ax.axvline(30, color="#c0392b", ls="--", lw=1)
    ax.text(31, 0.05, "30-minute goal", color="#c0392b", fontsize=8)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Minutes waited before reaching a window")
    ax.set_ylabel("Share of customers served within that time")
    ax.set_title("Simulated waits in the REAL ID peak month (April 2025), one average center")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="y", color="#eeeeee")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "queue_wait_april.png"))
    print("\nSaved results/ and queue_wait_april.png")


if __name__ == "__main__":
    main()
