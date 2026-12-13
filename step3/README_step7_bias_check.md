# PennDOT DVS project: Step 7, bias check

## Prompt (from the assignment)

> 7. Do a risk and ethics review. Check bias in the classifier, decide where a human
> must stay in the loop, and confirm privacy and records-retention compliance.

## How to run

```
pip install scipy
python step3/bias_check.py
```

Full output: `results/bias_check_output.txt`. Tables: `results/bias_group_accuracy.csv`
and `results/bias_style_rewrite_test.csv`.

## What it tests

1. Accuracy and "sent to a person" rate by writing style, age group and preferred
   language, with 95% confidence intervals and a chi-square test and a permutation test (the one to trust for small groups).
2. The same complaint rewritten informally and in non-native English (the Step 2
   rewrite rules). A fair model should not change its answer.
3. Group accuracy on the harder unseen-wording test.

## Results

| Test | Result |
|---|---|
| Writing style (standard test) | 95.2% / 94.8% / 93.8%; p = 0.82 |
| Age group (standard test) | 94.8% to 95.4%; p = 0.99 |
| Preferred language (standard test) | English 95.1%, Spanish 92.2% (95% CI 85-96%), other 98.4%; p = 0.20 |
| Rewritten informally | category changed 0.6% of the time |
| Rewritten in non-native English | category changed 0.7% of the time |
| Unseen wording, all groups | 36.5% to 41.0%; no significant difference (p >= 0.13) |

No group difference is statistically significant. A permutation test (added in the Step 1-7 review, because some groups have fewer than 5 expected errors) gives the same p-values within 0.02. The simple flag rule (below 95%
of the best group's accuracy, or 1.25x the lowest "sent to a person" rate) marked a
few small groups, which shows why flags need a significance test.

## Limits

The complaint text is synthetic and all in English, and the language column was
assigned at random. This check shows the method works; it cannot prove the model
is fair on real PennDOT complaints. The risk register lists re-running it on real
complaints before launch as a required PennDOT action.

The risk register, human-review points and compliance checklist are in the
"Risk register" and "Ethics and compliance" tabs of the PennDOT DVS Cost Model
spreadsheet.
