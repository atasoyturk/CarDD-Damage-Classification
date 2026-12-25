"""Classification metrics for single-label and multi-label predictions."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    multilabel_confusion_matrix,
)

from .common import CLASSES


def calculate_metrics(targets, probabilities, mode, threshold=0.5):
    targets, probabilities = np.asarray(targets), np.asarray(probabilities)
    if mode == "single":
        predicted = probabilities.argmax(axis=1)
        matrix = confusion_matrix(targets, predicted, labels=list(range(6)))
    else:
        predicted = (probabilities >= threshold).astype(int)
        matrix = multilabel_confusion_matrix(targets, predicted, labels=list(range(6)))
    report = classification_report(
        targets,
        predicted,
        labels=list(range(6)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    result = {
        "accuracy": float(accuracy_score(targets, predicted)),
        "accuracy_definition": "top-1 accuracy"
        if mode == "single"
        else "subset accuracy (all six labels must match)",
        "macro_f1": float(
            f1_score(
                targets,
                predicted,
                labels=list(range(6)),
                average="macro",
                zero_division=0,
            )
        ),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "n_images": len(targets),
    }
    if mode == "multi":
        result["label_accuracy"] = float((targets == predicted).mean())
        result["threshold"] = threshold
    return result, predicted
