"""
PennDOT DVS - Step 7: bias check of the complaint classifier
============================================================

Tests whether the Step 3 classifier treats groups of people differently.

1. Group accuracy   Accuracy and "sent to a person" rate by writing style, age
                    group and preferred language, with 95% confidence intervals
                    and a chi-square test (is accuracy independent of group?).
2. Same complaint,  Every test complaint written in standard English is rewritten
   different style  in short/informal style and in non-native-English style (the
                    same rewrite rules as Step 2). If the model is fair, the
                    category should not change. Reports how often it flips.
3. Unseen wording   Group accuracy again on the harder held-out-phrase test.

Disparity flag (ASSUMPTION): a group is flagged if its accuracy is below 95% of
the best group's accuracy, or its "sent to a person" rate is more than 1.25x the
lowest group's. These ratios are chosen for this project; there is no official
standard for complaint routing.

Run: python bias_check.py   (needs ../step2/data/complaints.csv)
"""

import importlib.util
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "step2", "data", "complaints.csv")
OUT = os.path.join(HERE, "results")
THRESHOLD = 0.60
SEED = 42

# reuse the exact rewrite rules from the Step 2 generator
spec = importlib.util.spec_from_file_location("gen", os.path.join(HERE, "..", "step2", "generate_synthetic_data.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


def model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=2000, C=4.0))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def perm_p(groups, correct, n_perm=5000, seed=SEED):
    """Permutation test of the chi-square statistic. Used because some groups have
    fewer than 5 expected errors, where the ordinary chi-square p-value is unreliable."""
    def stat(g):
        cont = pd.crosstab(g, correct)
        return chi2_contingency(cont)[0] if cont.shape[1] == 2 else 0.0
    obs = stat(groups)
    r = np.random.default_rng(seed)
    g = groups.to_numpy()
    hits = sum(stat(pd.Series(r.permutation(g), index=groups.index)) >= obs for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def group_table(te, test_name):
    rows = []
    for col in ["writing_style", "age_group", "preferred_language"]:
        cont = pd.crosstab(te[col], te.correct)
        p = chi2_contingency(cont)[1] if cont.shape == (cont.shape[0], 2) and cont.shape[0] > 1 else np.nan
        pp = perm_p(te[col], te.correct, n_perm=2000)
        best_acc = te.groupby(col).correct.mean().max()
        low_review = te.groupby(col).to_person.mean().min()
        for g, d in te.groupby(col):
            lo, hi = wilson(d.correct.sum(), len(d))
            acc, rev = d.correct.mean(), d.to_person.mean()
            flag = []
            if acc < 0.95 * best_acc:
                flag.append("accuracy gap")
            if low_review > 0 and rev > 1.25 * low_review:
                flag.append("more sent to a person")
            rows.append({"test": test_name, "group_type": col, "group": g, "n": len(d),
                         "accuracy": acc, "ci_low": lo, "ci_high": hi,
                         "sent_to_person": rev, "chi_square_p": p, "permutation_p": pp,
                         "flag": "; ".join(flag) if flag else ""})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(DATA)

    # 1. standard split
    tr, te = train_test_split(df, test_size=0.2, stratify=df.category, random_state=SEED)
    clf = model().fit(tr.complaint_text, tr.category)
    proba = clf.predict_proba(te.complaint_text)
    te = te.assign(predicted=clf.classes_[proba.argmax(1)], confidence=proba.max(1))
    te["correct"] = te.predicted == te.category
    te["to_person"] = te.confidence < THRESHOLD
    groups = group_table(te, "Standard test")

    # 2. same complaint, different style
    rng = np.random.default_rng(SEED)
    base = te[te.writing_style == "Standard"].copy()
    variants = {"Short / informal": lambda t: gen.informalize(rng, t),
                "Non-native English": lambda t: gen.non_native(rng, t)}
    flips = []
    for name, f in variants.items():
        rewritten = base.complaint_text.map(f)
        p2 = clf.predict_proba(rewritten)
        pred2 = clf.classes_[p2.argmax(1)]
        flips.append({"rewritten_as": name, "complaints": len(base),
                      "text_actually_changed": float((rewritten != base.complaint_text).mean()),
                      "category_flipped": float((pred2 != base.predicted).mean()),
                      "accuracy_original": float(base.correct.mean()),
                      "accuracy_rewritten": float((pred2 == base.category).mean()),
                      "sent_to_person_original": float(base.to_person.mean()),
                      "sent_to_person_rewritten": float((p2.max(1) < THRESHOLD).mean())})
    flips = pd.DataFrame(flips)

    # 3. unseen wording (pool the 4 held-out folds)
    pooled = []
    for fold in range(4):
        m = df.issue_phrase_id % 4 == fold
        c2 = model().fit(df.loc[~m, "complaint_text"], df.loc[~m, "category"])
        pr = c2.predict_proba(df.loc[m, "complaint_text"])
        part = df[m].assign(predicted=c2.classes_[pr.argmax(1)], confidence=pr.max(1))
        pooled.append(part)
    un = pd.concat(pooled)
    un["correct"] = un.predicted == un.category
    un["to_person"] = un.confidence < THRESHOLD
    groups = pd.concat([groups, group_table(un, "Unseen wording")], ignore_index=True)

    groups.to_csv(os.path.join(OUT, "bias_group_accuracy.csv"), index=False)
    flips.to_csv(os.path.join(OUT, "bias_style_rewrite_test.csv"), index=False)

    pd.set_option("display.width", 170)
    print("1 and 3. Accuracy by group (95% CI) and chi-square p-value")
    print(groups.round(3).to_string(index=False))
    print("\n2. Same complaint rewritten in another style")
    print(flips.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
