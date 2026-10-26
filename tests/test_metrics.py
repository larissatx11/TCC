from cimt_experiment.metrics import classification_metrics


def test_classification_metrics_include_all_proposal_metrics() -> None:
    metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.7, 0.8, 0.9])
    assert set(("accuracy", "precision", "sensitivity", "specificity", "f1_score", "auc_roc")) <= set(metrics)
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 0.5
