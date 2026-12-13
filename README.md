# PennDOT DVS: AI proposal and interactive simulator

CICS A.I. final project. It proposes an AI REAL ID document pre-check and
AI complaint routing for PennDOT's Driver and Vehicle Services (DVS), then tests
both on synthetic data.

| Path | What it is |
|---|---|
| `PennDOT_DVS_Problem_Brief.docx` | Problem brief |
| `step2/` | Step 2: synthetic data generator (Faker + NumPy) and the generated data, matched to the cost-model baseline |
| `step3/` | Step 3: SimPy queue simulation (as-is vs. AI pre-check) and scikit-learn complaint classifier. Step 7: bias check. Original results are in `step3/results/` |
| `app.py` | Interactive app (Streamlit) that runs the Step 3 and Step 7 code with adjustable inputs |

All records are synthetic. No real person's information is used.

## Run the app

Requires Python 3.9+.

```
git clone <this repo's URL>
cd <repo folder>
./run_app.sh
```

Then open http://localhost:8510. On first run the script creates `.venv/` and
installs `requirements.txt`. On a Mac you can also double-click
**Start PennDOT Simulator.command**.

To re-run the original scripts instead:

```
python step2/generate_synthetic_data.py   # run from inside step2/
python step3/queue_simulation.py
python step3/complaint_classifier.py
python step3/bias_check.py
```

## App tabs

- **Queue simulation**: the SimPy model of one average license center, as-is
  versus AI REAL ID pre-check. You can change the number of windows, the period
  (full year or a single month), replications, REAL ID volume, the document
  problem rate, pre-check adoption, the auto-approve share, and the share of
  problems caught. Expected, Best and Worst presets match the Step 3 and Step 5
  inputs.
- **Complaint classifier**: standard and unseen-wording tests at an adjustable
  confidence threshold, a confusion matrix, and a box where you can type any
  complaint to see how it is routed.
- **Bias check**: Step 7 group accuracy with Wilson CIs, chi-square and
  permutation p-values, and the style-rewrite test.
- **Data & assumptions**: Step 2 validation report, data previews, and the
  original READMEs.

`app.py` imports the Step 3 and Step 7 modules and calls their functions
unchanged. It only adds inputs, caching and charts.
