# Post-Competition Evaluation

This project was built for an unsupervised datathon task: the original dataset did not include ground-truth bot/human or manipulative/organic labels. The core system therefore reports explainable risk scores, risk bands, reason codes, and evidence artifacts instead of claiming supervised accuracy.

After the final, `jury_inputs/JURI_CEVAP_ANAHTARI.csv` became available locally. That file is intentionally not committed because `jury_inputs/*` is ignored. The answer key can still be used as a post-competition calibration and regression benchmark.

## Baseline Command

```bash
python scripts/evaluate_jury_predictions.py \
  artifacts/jury_predictions_YARISMACI_TEST_GIRDISI.csv \
  jury_inputs/JURI_CEVAP_ANAHTARI.csv
```

The prediction CSV stores the 0-1 risk score in the `label` column for jury submission compatibility. The evaluation script auto-detects this column when `risk_score` is not present.

## Current Baseline

Baseline file:

```text
artifacts/jury_predictions_YARISMACI_TEST_GIRDISI.csv
```

Answer key:

```text
jury_inputs/JURI_CEVAP_ANAHTARI.csv
```

The answer key contains 443 matched rows:

| Truth label | Rows |
|---|---:|
| 0 | 221 |
| 1 | 222 |

Fixed threshold results:

| Threshold | Accuracy | Balanced accuracy | F1 | Precision | Recall | TP | TN | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.45 | 0.535 | 0.536 | 0.270 | 0.633 | 0.171 | 38 | 199 | 22 | 184 |
| 0.50 | 0.535 | 0.536 | 0.270 | 0.633 | 0.171 | 38 | 199 | 22 | 184 |
| 0.65 | 0.530 | 0.531 | 0.194 | 0.694 | 0.113 | 25 | 210 | 11 | 197 |

Best F1 in a 0.001 threshold sweep:

| Threshold | Accuracy | Balanced accuracy | F1 | Precision | Recall |
|---:|---:|---:|---:|---:|---:|
| 0.063 | 0.621 | 0.620 | 0.696 | 0.582 | 0.865 |

## Interpretation

The current competition model is conservative. It was tuned to surface high-confidence manipulation evidence, not to maximize recall on a later binary answer key.

The answer key appears broader than the original risk-band definition. Many false negatives are texts that discuss phishing, scams, suspicious emails, or public safety warnings, but do not necessarily contain direct manipulative intent under the original evidence scoring rules. This is a useful signal for a separate post-competition mode:

- `evidence_mode`: keep the current explainable, high-confidence risk scoring behavior.
- `calibrated_text_mode`: use the answer key to tune text-only thresholds and improve binary recall.

Future model changes should report both modes separately so the repository remains honest about the original unsupervised task and the later supervised calibration opportunity.
