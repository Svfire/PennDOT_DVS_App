"""
PennDOT DVS - Step 3b: complaint text classifier (scikit-learn)
===============================================================

Routes each synthetic complaint (Step 2, data/complaints.csv) to one of seven
categories: REAL ID documents, wait times, call center, registration/title
delays, data entry errors, CDL, online services.

Model: TF-IDF word and word-pair features + logistic regression.

Three tests:
  1. Standard test   80/20 split, stratified by category.
  2. Unseen wording  Each category has 12 issue phrases. The model trains on 9
                     and is tested on the other 3, rotating through 4 folds. This is closer to real
                     complaints, whose wording the model has never seen.
  3. Human review    Complaints the model is less than CONFIDENCE_THRESHOLD sure
                     about go to a person. Reports how many go to a person and
                     how accurate the automatic ones are.

Also reports accuracy by writing style, age group and preferred language (a
first look at the Step 7 bias check).

Run: python complaint_classifier.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA = os.path.join(os.path.dirname(__file__), "..", "step2", "data", "complaints.csv")
OUT = os.path.join(os.path.dirname(__file__), "results")
CONFIDENCE_THRESHOLD = 0.60   # ASSUMPTION: below this, a person routes the complaint
SEED = 42


def model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=4.0),
    )


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(DATA)
    labels = sorted(df.category.unique())

    # ---------------- Test 1: standard split ----------------
    tr, te = train_test_split(df, test_size=0.2, stratify=df.category, random_state=SEED)
    clf = model().fit(tr.complaint_text, tr.category)
    pred = clf.predict(te.complaint_text)
    proba = clf.predict_proba(te.complaint_text).max(axis=1)
    te = te.assign(predicted=pred, confidence=proba, correct=pred == te.category)

    acc = accuracy_score(te.category, pred)
    f1 = f1_score(te.category, pred, average="macro")
    report = classification_report(te.category, pred, output_dict=True)
    pd.DataFrame(report).T.to_csv(os.path.join(OUT, "classifier_report_standard.csv"))
    cm = pd.DataFrame(confusion_matrix(te.category, pred, labels=labels), index=labels, columns=labels)
    cm.to_csv(os.path.join(OUT, "classifier_confusion_matrix.csv"))

    # ---------------- Test 2: unseen wording ----------------
    # each category has 12 issue phrases; fold k holds out phrases k, k+4, k+8
    unseen_rows = []
    for fold in range(4):
        test_mask = df.issue_phrase_id % 4 == fold
        m = model().fit(df.loc[~test_mask, "complaint_text"], df.loc[~test_mask, "category"])
        p = m.predict(df.loc[test_mask, "complaint_text"])
        conf = m.predict_proba(df.loc[test_mask, "complaint_text"]).max(axis=1)
        ok = p == df.loc[test_mask, "category"].to_numpy()
        hi = conf >= CONFIDENCE_THRESHOLD
        unseen_rows.append({"fold": fold, "test_size": int(test_mask.sum()),
                            "accuracy": accuracy_score(df.loc[test_mask, "category"], p),
                            "macro_f1": f1_score(df.loc[test_mask, "category"], p, average="macro"),
                            "share_sent_to_person": 1 - hi.mean(),
                            "accuracy_of_automatic": ok[hi].mean() if hi.any() else np.nan})
    unseen = pd.DataFrame(unseen_rows)
    unseen.to_csv(os.path.join(OUT, "classifier_unseen_wording.csv"), index=False)

    # ---------------- Test 3: human review threshold ----------------
    auto = te[te.confidence >= CONFIDENCE_THRESHOLD]
    review = pd.DataFrame([
        ("Complaints in test set", len(te)),
        ("Sent to automatic routing", len(auto)),
        ("Sent to a person (low confidence)", len(te) - len(auto)),
        ("Share automated", len(auto) / len(te)),
        ("Accuracy of automatic routing", auto.correct.mean()),
        ("Accuracy if everything were automatic", te.correct.mean()),
    ], columns=["measure", "value"])
    review.to_csv(os.path.join(OUT, "classifier_human_review.csv"), index=False)

    # ---------------- Fairness preview ----------------
    groups = []
    for col in ["writing_style", "age_group", "preferred_language"]:
        g = te.groupby(col).agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                sent_to_person=("confidence", lambda c: (c < CONFIDENCE_THRESHOLD).mean()))
        g.insert(0, "group_type", col)
        groups.append(g.reset_index().rename(columns={col: "group"}))
    fairness = pd.concat(groups, ignore_index=True)
    fairness.to_csv(os.path.join(OUT, "classifier_accuracy_by_group.csv"), index=False)

    te.to_csv(os.path.join(OUT, "classifier_test_predictions.csv"), index=False)

    # ---------------- print ----------------
    pd.set_option("display.width", 160)
    print(f"Complaints: {len(df):,}  (train {len(tr):,} / test {len(te):,})")
    print(f"\nTest 1, standard split: accuracy {acc:.3f}, macro F1 {f1:.3f}")
    print(pd.DataFrame(report).T.loc[labels, ["precision", "recall", "f1-score", "support"]].round(3).to_string())
    print("\nConfusion matrix (rows = true, columns = predicted)")
    print(cm.to_string())
    print(f"\nTest 2, unseen wording: mean accuracy {unseen.accuracy.mean():.3f}, mean macro F1 {unseen.macro_f1.mean():.3f}")
    print(unseen.round(3).to_string(index=False))
    print(f"\nTest 3, human review below {CONFIDENCE_THRESHOLD:.0%} confidence")
    print(review.round(3).to_string(index=False))
    print("\nAccuracy by group (test set)")
    print(fairness.round(3).to_string(index=False))

    # chart: confusion matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    short = {"Call center / phone": "Call center", "Commercial license (CDL)": "CDL",
             "Incorrect record / data entry error": "Data entry error",
             "Online services / website": "Online", "REAL ID documents": "REAL ID docs",
             "Registration and title delays": "Reg./title delays", "Wait times at centers": "Center waits"}
    names = [short[l] for l in labels]
    norm = cm.div(cm.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if norm.values[i, j] > 0.6 else "#222222")
    ax.set_xticks(range(len(labels)), names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), names, fontsize=8)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.set_title(f"Complaint classifier, standard test (accuracy {acc:.1%})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "classifier_confusion_matrix.png"))
    print("\nSaved results/")


if __name__ == "__main__":
    main()
