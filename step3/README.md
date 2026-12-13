# PennDOT DVS project: Step 3, the proposed ("to-be") solution

Two working models, both built on the Step 2 synthetic data.

## Prompt (from the assignment)

> 3. Build the proposed ("to-be") solution. Depending on the team, this could be:
> a working RPA bot (UiPath Community or Power Automate Desktop, both free), a text
> classifier on synthetic complaints (scikit-learn), a discrete-event simulation
> comparing queue times before and after (SimPy).

Built: the SimPy simulation and the scikit-learn classifier.

## How to run

Keep the `step2` and `step3` folders side by side (step3 reads `../step2/data`).

```
pip install faker numpy pandas simpy scikit-learn matplotlib
python step2/generate_synthetic_data.py      # run from inside step2/
python step3/queue_simulation.py
python step3/complaint_classifier.py
```

Full console output is saved in `results/queue_simulation_output.txt` and
`results/classifier_output.txt`.

---

## 3a. Queue simulation (queue_simulation.py)

**What it models.** One average driver license center through all of 2025. Each
day's arrivals and service times come from the Step 2 counter visits (thinned to one
center's share). Customers wait for the next open examiner window. Examiners take
staggered 30-minute lunches between 11:00 and 1:30.

**The to-be change: an AI document pre-check for REAL ID.** Before the visit, the
applicant uploads photos of their documents. The tool checks them against
PennDOT's document rules and flags problems (name mismatch, missing proof of
address, non-certified copies) so they can be fixed before the trip.

| To-be input | Value | Label |
|---|---|---|
| REAL ID applicants who use the pre-check | 40% | Benchmark (California) |
| Uploaded documents approved automatically | 55% | Benchmark (California) |
| Repeat-visit rate for pre-check users | 3% (from 10%) | Benchmark (New York: 97% one visit) |
| Counter review time saved per approved document | 30 sec | Benchmark (California) |

**Calibration.** PennDOT's official result is 90% of customers served within 30
minutes. In the simulation, 5 windows gives 82% and 6 windows gives 96%, so both
are reported (number of windows is an assumption).

**Results: one average center, full year (mean of 5 runs)**

| Measure | 5 windows: as-is | 5 windows: to-be | 6 windows: as-is | 6 windows: to-be |
|---|---|---|---|---|
| Average wait (min) | 12.1 | 10.4 | 4.3 | 3.4 |
| 90th-percentile wait (min) | 43.2 | 37.9 | 15.7 | 12.5 |
| Served within 30 min | 83.6% | 86.2% | 96.3% | 98.0% |
| Waited over 60 min | 4.9% | 2.8% | 0.1% | 0.04% |
| Visits per center per year | 41,050 | 40,579 | 41,050 | 40,579 |

**Results: peak month, April 2025 (REAL ID rush), 5 windows**

| Measure | As-is | To-be | Change |
|---|---|---|---|
| Average wait (min) | 33.7 | 29.2 | -4.5 |
| 90th-percentile wait (min) | 76.5 | 66.4 | -10.1 |
| Served within 30 min | 49.7% | 53.8% | +4.1 points |
| Waited over 60 min | 22.4% | 15.3% | -7.1 points |

**Statewide effects (5% sample x 20)**

| Measure | Per year |
|---|---|
| REAL ID document problems caught before the visit | 35,660 |
| Repeat REAL ID visits avoided | 35,660 |
| Counter hours saved | 12,894 |

Chart: `results/queue_wait_april.png` (one run of April, so its averages differ
slightly from the 5-run table).

**Step 5 scenario re-runs** (added in the Step 1-7 review): the simulation is also
run with the best-case and worst-case inputs.

| Case | Windows | As-is wait | To-be wait | Reduction |
|---|---|---|---|---|
| Best (15% problem rate, 60% use, 70% auto-approved, 80% caught) | 5 | 13.4 min | 9.3 min | 4.1 min |
| Worst (REAL ID volume halved, 5% problem rate, 20% use, 38% auto-approved, 40% caught) | 6 | 0.47 min | 0.47 min | about 0 |

**Limits.** No center had customers still waiting at closing time in the average
case, so backlog shows up as repeat visits, not end-of-day queues. Real centers
differ in size; the model uses one average center.

---

## 3b. Complaint classifier (complaint_classifier.py)

**What it does.** Reads a complaint and routes it to one of 7 categories so it
reaches the right team. Model: TF-IDF word and word-pair features with logistic
regression. Complaints the model is less than 60% sure about go to a person
(threshold is an assumption).

**Results**

| Test | Accuracy | Macro F1 | Notes |
|---|---|---|---|
| 1. Standard 80/20 split | 95.0% | 0.95 | Test complaints use the same issue phrases as training |
| 2. Unseen wording (hold out 3 of 12 phrases per category) | 38.5% | 0.34 | Closer to real complaints, whose wording the model has never seen |

| Human review (standard test) | Value |
|---|---|
| Routed automatically | 93.1% |
| Sent to a person | 6.9% |
| Accuracy of automatic routing | 98.0% |

On unseen wording, about 89% of complaints fall below the 60% threshold and go to a
person, but the few the model is confident about are mostly wrong (0-27% correct
by fold).

**Accuracy by group (standard test, first look for Step 7)**

| Group | Accuracy | Sent to a person |
|---|---|---|
| Standard writing | 95.2% | 6.9% |
| Short / informal writing | 94.8% | 8.0% |
| Non-native English | 93.8% | 4.2% |
| Ages 16-24 / 25-44 / 45-64 / 65+ | 94.8% / 95.0% / 94.9% / 95.4% | |
| Spanish preferred (text is English; assigned at random) | 92.2% | 13.7% |

Chart: `results/classifier_confusion_matrix.png`

**What the results mean.** The model routes familiar wording well, but it does not
understand new wording. A real PennDOT system would need training on real,
labelled PennDOT complaints (or a pretrained language model), and a person must
review low-confidence complaints. The confident-but-wrong results on new wording
are the main risk to carry into Step 7.
