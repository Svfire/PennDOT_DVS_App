# PennDOT DVS project: Step 2, synthetic data

All records here are fake. No real person's information is used. Names, birthdays
and ZIP codes come from the Faker library. Volumes and times match the Step 1
baseline in the "PennDOT DVS Cost Model" spreadsheet.

## Prompt (from the assignment)

> 2. Generate synthetic data that mimics the real volumes and categories, using
> Python with Faker and NumPy.

## How to run

```
pip install faker numpy pandas
python generate_synthetic_data.py              # 5% sample of one year (default)
python generate_synthetic_data.py --scale 1    # full year, about 3.2 million counter rows
```

The seed is fixed (42), so the same command always gives the same data.

## Files in data/

| File | Rows (5% sample) | What one row is |
|---|---|---|
| counter_transactions.csv | 156,298 | One license-center visit: standard, REAL ID first visit, or REAL ID repeat visit (linked to the first visit) |
| call_center_contacts.csv | 39,328 | One call handled by an agent, with category, handle time and time to answer |
| customer_emails.csv | 8,519 | One customer email handled by an agent |
| complaints.csv | 5,000 | One labelled complaint for the Step 3 text classifier |
| validation_report.csv | 11 | Synthetic totals compared with the baseline inputs |

To compare with the cost model, multiply sample counts by 20 (1 / 0.05).

## Results: does the synthetic data match the baseline?

| Measure | Baseline input | Synthetic result | Difference |
|---|---|---|---|
| Standard counter visits per year | 1,750,000 | 1,750,000 | +0.00% |
| REAL ID first visits per year | 1,250,000 | 1,250,000 | +0.00% |
| Repeat REAL ID visits per year | 125,000 | 125,960 | +0.77% |
| Call-center contacts per year | 786,587 | 786,560 | -0.00% |
| Emails per year | 170,377 | 170,380 | +0.00% |
| Standard minutes per visit | 6.27 | 6.28 | +0.13% |
| REAL ID minutes per visit | 8.27 | 8.29 | +0.21% |
| Repeat-visit minutes | 6.27 | 6.28 | +0.19% |
| Minutes per call | 13.82 | 13.62 | -1.48% |
| Minutes per email | 8.00 | 7.99 | -0.13% |
| Average time to answer a call (min) | 5.08 | 5.07 | -0.21% |

All volumes match within 1%. Call minutes run 1.5% low because each call category
uses its own Michigan average (12.33 to 14.08 minutes) instead of the single
13.82-minute driver's license figure in the cost model.

## Where the numbers come from

| Input | Value | Label |
|---|---|---|
| License center customers per year | 3,000,000 | Official (2019 Transportation Performance Report) |
| REAL IDs issued, 2025 | 1,250,000 | Official (DVS Accomplishments) |
| Calls and emails by month | 9 published months | Official (State Transportation Commission books) |
| Unpublished months (Apr-Sep 2025) | Filled evenly so the year matches the annualized total | Calculated |
| Average time to answer a call | 5.08 min | Official (PennDOT, early 2026) |
| Counter minutes | 6.27 | Benchmark (Maryland) |
| REAL ID document review | 4 documents x 30 sec | Official (PA list) x Benchmark (California) |
| Call minutes by category | 12.33-14.08 | Benchmark (Michigan audit) |
| Number of centers | 76 | Official |
| State holidays (closed) | 12 days in 2025 | Official |
| Repeat-visit rate | 10% | Assumption |
| Email minutes | 8 | Assumption |
| Mix of visit types, call categories, problem reasons | See code | Assumption |
| REAL ID demand heavier Jan-May 2025 | Monthly weights | Assumption |
| Open Tuesday-Saturday, 8:30-4:15, late-morning peak | | Assumption |
| Spread of handling times (lognormal, sigma 0.5) | | Assumption |
| Complaint count, categories and wording | 5,000 in 7 categories | Assumption (PA publishes no complaint data) |

## Known limits (carry into Step 5 and Step 7)

1. Pennsylvania publishes no complaint data, so the complaint text is built from 12
   issue phrases per category (based on the problem areas in the research doc), plus
   random openers, details and closers. The issue_phrase_id column lets Step 3 test
   the classifier on phrases it never saw in training.
2. About 15% of complaints mention a second topic, and 30% are written informally or
   in non-native English, to make classification harder and to give Step 7 a bias test.
3. The preferred_language column is assigned at random and all text is in English,
   so it cannot test language bias on its own.
4. Repeat REAL ID visits that would fall after Dec 31 wrap to early January, standing
   in for the previous year's late-year problems. (An earlier version piled them on
   Dec 31; fixed in the Step 1-7 review.)
5. Centers are numbered DLC-001 to DLC-076 with customers spread evenly; real centers
   differ in size.
