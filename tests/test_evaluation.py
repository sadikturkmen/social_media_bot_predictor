from __future__ import annotations

import csv

from datastar_risk.evaluation import evaluate


def _write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_evaluate_prediction_scores_against_answer_key(tmp_path):
    predictions = tmp_path / "predictions.csv"
    answers = tmp_path / "answers.csv"
    _write_rows(
        predictions,
        [
            {"test_id": "a", "label": "0.90"},
            {"test_id": "b", "label": "0.10"},
            {"test_id": "c", "label": "0.60"},
            {"test_id": "d", "label": "0.20"},
        ],
    )
    _write_rows(
        answers,
        [
            {"test_id": "a", "label": "1"},
            {"test_id": "b", "label": "0"},
            {"test_id": "c", "label": "0"},
            {"test_id": "d", "label": "1"},
        ],
    )

    summary = evaluate(
        predictions_csv=predictions,
        answer_key_csv=answers,
        id_column="test_id",
        truth_column="label",
        score_column=None,
        sweep_step=0.5,
    )

    assert summary["matched_rows"] == 4
    assert summary["score_column"] == "label"
    threshold_050 = next(item for item in summary["fixed_thresholds"] if item["threshold"] == 0.5)
    assert threshold_050["true_positive"] == 1
    assert threshold_050["true_negative"] == 1
    assert threshold_050["false_positive"] == 1
    assert threshold_050["false_negative"] == 1
