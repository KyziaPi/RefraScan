# ============================================================
# src/evaluate.py
# Model Evaluation and Performance Metrics
# ============================================================

<<<<<<< HEAD
=======
import json
import os

>>>>>>> TAIMMA
import numpy as np
import pandas as pd

from sklearn.metrics import (
<<<<<<< HEAD
=======
    average_precision_score,
>>>>>>> TAIMMA
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
<<<<<<< HEAD
    precision_score,
    recall_score,
=======
    precision_recall_curve,
    precision_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
    roc_curve,
>>>>>>> TAIMMA
)


# ============================================================
# Configuration
# ============================================================

CLASS_NAMES = ["Emmetropia", "Myopia", "Hyperopia"]


# ============================================================
# Prediction
# ============================================================

def predict_generator(model, generator, n_samples):
    """Collect exactly n_samples predictions from a finite generator."""
    steps = (
        int(np.ceil(n_samples / generator.batch_size))
        if hasattr(generator, "batch_size")
        else None
    )

    y_prob = model.predict(
        generator,
        steps=steps,
        verbose=0,
    )

    return y_prob[:n_samples]


# ============================================================
# Evaluation Metrics
# ============================================================

def evaluate_predictions(y_true, y_pred, class_names=CLASS_NAMES, verbose=True):
    """Compute evaluation metrics and confusion matrix."""

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=np.arange(len(class_names)),
        ),
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    result["classification_report"] = report

    for class_name in class_names:
        result[f"{class_name}_precision"] = report[class_name]["precision"]
        result[f"{class_name}_recall"] = report[class_name]["recall"]
        result[f"{class_name}_f1"] = report[class_name]["f1-score"]

    if verbose:
        print("\n--- Classification Report ---")
        print(
            classification_report(
                y_true,
                y_pred,
                labels=np.arange(len(class_names)),
                target_names=class_names,
                zero_division=0,
            )
        )

        print("--- Evaluation Metrics ---")
        print(f"Accuracy          : {result['accuracy']:.4f}")
        print(f"Balanced Accuracy : {result['balanced_accuracy']:.4f}")
        print(f"Macro Precision   : {result['macro_precision']:.4f}")
        print(f"Macro Recall      : {result['macro_recall']:.4f}")
        print(f"Macro F1          : {result['macro_f1']:.4f}")

        print("\nConfusion Matrix:")
        print(result["confusion_matrix"])

    return result


# ============================================================
# Model Evaluation
# ============================================================

def evaluate_model(model, test_ds, y_true, steps=None, class_names=CLASS_NAMES):
    """Evaluate a model using a deterministic generator."""

    print("\n--- Running Inference ---")

    y_pred_probs = model.predict(
        test_ds,
        steps=steps,
        verbose=0,
    )

    y_pred_probs = y_pred_probs[:len(y_true)]
    y_pred = np.argmax(y_pred_probs, axis=1)

    result = evaluate_predictions(
        y_true,
        y_pred,
        class_names=class_names,
    )

    result["y_true"] = np.asarray(y_true)[:len(y_pred)]
    result["y_pred"] = y_pred
    result["y_pred_probs"] = y_pred_probs

    return result


<<<<<<< HEAD
=======
def _canonicalize_source(value):
    if pd.isna(value):
        raise ValueError("Source labels must not be missing.")

    source = str(value).strip()
    compact = "".join(character for character in source.lower() if character.isalnum())
    if not source:
        raise ValueError("Source labels must not be empty.")
    if "papila" in compact:
        return "PAPILA"
    if "auf" in compact:
        return "AUF-MC"
    return source


def _finite_float(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _score_probabilities(
    y_true,
    y_prob,
    class_names,
    calibration_bins,
    scope,
    include_curves,
):
    n_classes = len(class_names)
    y_pred = np.argmax(y_prob, axis=1)
    labels = np.arange(n_classes)
    support = np.bincount(y_true, minlength=n_classes)
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": (
            float(np.mean(recall)) if np.all(support > 0) else None
        ),
        "macro_precision": float(np.mean(precision)),
        "macro_f1": float(np.mean(class_f1)),
        "multiclass_brier": float(
            np.mean(np.sum(np.square(y_prob - one_hot), axis=1))
        ),
    }

    for class_index, class_name in enumerate(class_names):
        metrics[f"recall_{class_name}"] = (
            float(recall[class_index]) if support[class_index] else None
        )
        metrics[f"precision_{class_name}"] = float(precision[class_index])
        metrics[f"f1_{class_name}"] = float(class_f1[class_index])
        metrics[f"brier_{class_name}"] = float(
            np.mean(np.square(y_prob[:, class_index] - one_hot[:, class_index]))
        )

    confidence = np.max(y_prob, axis=1)
    correct = (y_pred == y_true).astype(np.float64)
    bin_indices = np.minimum(
        (confidence * calibration_bins).astype(int),
        calibration_bins - 1,
    )
    calibration_curve = []
    ece = 0.0
    for bin_index in range(calibration_bins):
        in_bin = bin_indices == bin_index
        count = int(np.count_nonzero(in_bin))
        if count:
            mean_confidence = float(np.mean(confidence[in_bin]))
            accuracy = float(np.mean(correct[in_bin]))
            ece += count / len(y_true) * abs(accuracy - mean_confidence)
        else:
            mean_confidence = None
            accuracy = None
        calibration_curve.append(
            {
                "scope": scope,
                "bin": bin_index,
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    metrics["top_label_ece"] = float(ece)

    confusion = confusion_matrix(y_true, y_pred, labels=labels)
    row_totals = confusion.sum(axis=1, keepdims=True)
    normalized_confusion = np.divide(
        confusion,
        row_totals,
        out=np.full(confusion.shape, np.nan, dtype=np.float64),
        where=row_totals != 0,
    )
    normalized_confusion = [
        [_finite_float(value) for value in row]
        for row in normalized_confusion
    ]

    roc_curve_rows = []
    pr_curve_rows = []
    roc_aucs = []
    average_precisions = []
    for class_index, class_name in enumerate(class_names):
        binary_target = (y_true == class_index).astype(np.int32)
        if np.unique(binary_target).size < 2:
            roc_auc = None
            average_precision = None
        else:
            roc_auc = float(
                roc_auc_score(binary_target, y_prob[:, class_index])
            )
            average_precision = float(
                average_precision_score(binary_target, y_prob[:, class_index])
            )
            if include_curves:
                fpr, tpr, thresholds = roc_curve(
                    binary_target,
                    y_prob[:, class_index],
                    drop_intermediate=False,
                )
                roc_curve_rows.extend(
                    {
                        "scope": scope,
                        "class": class_name,
                        "false_positive_rate": float(false_positive_rate),
                        "true_positive_rate": float(true_positive_rate),
                        "threshold": _finite_float(threshold),
                    }
                    for false_positive_rate, true_positive_rate, threshold in zip(
                        fpr, tpr, thresholds
                    )
                )
                curve_precision, curve_recall, pr_thresholds = (
                    precision_recall_curve(
                        binary_target,
                        y_prob[:, class_index],
                    )
                )
                pr_curve_rows.extend(
                    {
                        "scope": scope,
                        "class": class_name,
                        "precision": float(point_precision),
                        "recall": float(point_recall),
                        "threshold": (
                            float(pr_thresholds[index])
                            if index < len(pr_thresholds)
                            else None
                        ),
                    }
                    for index, (point_precision, point_recall) in enumerate(
                        zip(curve_precision, curve_recall)
                    )
                )

        metrics[f"roc_auc_{class_name}"] = roc_auc
        metrics[f"average_precision_{class_name}"] = average_precision
        roc_aucs.append(roc_auc)
        average_precisions.append(average_precision)

    metrics["macro_roc_auc_ovr"] = (
        float(np.mean(roc_aucs))
        if all(value is not None for value in roc_aucs)
        else None
    )
    metrics["macro_average_precision_ovr"] = (
        float(np.mean(average_precisions))
        if all(value is not None for value in average_precisions)
        else None
    )

    return {
        "metrics": metrics,
        "confusion_matrix": confusion.tolist(),
        "normalized_confusion_matrix": normalized_confusion,
        "calibration_curve": calibration_curve,
        "roc_curve": roc_curve_rows,
        "pr_curve": pr_curve_rows,
    }


def _cluster_bootstrap_intervals(
    y_true,
    y_prob,
    patient_ids,
    class_names,
    calibration_bins,
    n_bootstrap,
    random_state,
    scope,
):
    groups, inverse = np.unique(patient_ids, return_inverse=True)
    cluster_rows = [
        np.flatnonzero(inverse == cluster_index)
        for cluster_index in range(len(groups))
    ]
    rng = np.random.default_rng(random_state)
    metric_samples = None

    for _ in range(n_bootstrap):
        selected_clusters = rng.integers(
            0, len(cluster_rows), size=len(cluster_rows)
        )
        sample_indices = np.concatenate(
            [cluster_rows[index] for index in selected_clusters]
        )
        sample_metrics = _score_probabilities(
            y_true[sample_indices],
            y_prob[sample_indices],
            class_names,
            calibration_bins,
            scope,
            include_curves=False,
        )["metrics"]
        if metric_samples is None:
            metric_samples = {name: [] for name in sample_metrics}
        for metric_name, value in sample_metrics.items():
            if value is not None and np.isfinite(value):
                metric_samples[metric_name].append(float(value))

    intervals = {}
    for metric_name, samples in metric_samples.items():
        if samples:
            lower, upper = np.percentile(samples, [2.5, 97.5])
            intervals[metric_name] = {
                "lower": float(lower),
                "upper": float(upper),
                "valid_replicates": len(samples),
                "requested_replicates": n_bootstrap,
                "method": "patient-cluster percentile bootstrap",
            }
        else:
            intervals[metric_name] = {
                "lower": None,
                "upper": None,
                "valid_replicates": 0,
                "requested_replicates": n_bootstrap,
                "method": "patient-cluster percentile bootstrap",
            }
    return intervals


def evaluate_holdout_diagnostics(
    y_true,
    y_prob,
    source_labels,
    patient_ids,
    class_names=CLASS_NAMES,
    n_bootstrap=2000,
    calibration_bins=10,
    random_state=42,
):
    """Compute source-specific holdout metrics with patient-cluster CIs."""
    class_names = list(class_names)
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    source_labels = np.asarray(source_labels, dtype=object)
    patient_ids = np.asarray(patient_ids, dtype=object)
    n_classes = len(class_names)

    if n_classes < 2 or len(set(class_names)) != n_classes:
        raise ValueError("class_names must contain at least two unique labels.")
    if y_true.ndim != 1 or source_labels.ndim != 1 or patient_ids.ndim != 1:
        raise ValueError("Labels, sources, and patient IDs must be one-dimensional.")
    if not len(y_true):
        raise ValueError("Holdout predictions must not be empty.")
    if not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1.")
    if not isinstance(calibration_bins, (int, np.integer)) or calibration_bins < 2:
        raise ValueError("calibration_bins must be at least 2.")
    if y_prob.shape != (len(y_true), n_classes):
        raise ValueError(
            f"Expected probability shape {(len(y_true), n_classes)}, "
            f"received {y_prob.shape}."
        )
    if len(source_labels) != len(y_true) or len(patient_ids) != len(y_true):
        raise ValueError(
            "Labels, probabilities, sources, and patient IDs must have equal length."
        )
    if np.any((y_true < 0) | (y_true >= n_classes)):
        raise ValueError("Holdout labels contain values outside the class mapping.")
    if not np.isfinite(y_prob).all() or np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("Predicted probabilities must be finite values in [0, 1].")
    if not np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Each multiclass probability row must sum to 1.")
    if pd.isna(source_labels).any() or pd.isna(patient_ids).any():
        raise ValueError("Source labels and patient IDs must not be missing.")

    canonical_sources = np.asarray(
        [_canonicalize_source(value) for value in source_labels],
        dtype=object,
    )
    patient_ids = np.asarray([str(value) for value in patient_ids], dtype=object)
    scopes = [("overall", np.arange(len(y_true)))]
    scopes.extend(
        (
            f"source:{source}",
            np.flatnonzero(canonical_sources == source),
        )
        for source in sorted(set(canonical_sources))
    )

    scope_results = {}
    roc_curves = []
    pr_curves = []
    for scope_index, (scope, indices) in enumerate(scopes):
        scope_y_true = y_true[indices]
        scope_y_prob = y_prob[indices]
        scope_patient_ids = patient_ids[indices]
        scored = _score_probabilities(
            scope_y_true,
            scope_y_prob,
            class_names,
            calibration_bins,
            scope,
            include_curves=True,
        )
        intervals = _cluster_bootstrap_intervals(
            scope_y_true,
            scope_y_prob,
            scope_patient_ids,
            class_names,
            calibration_bins,
            n_bootstrap,
            random_state + scope_index,
            scope,
        )
        class_counts = np.bincount(
            scope_y_true, minlength=n_classes
        )
        scope_results[scope] = {
            "records": int(len(indices)),
            "patients": int(len(np.unique(scope_patient_ids))),
            "class_counts": {
                class_names[class_index]: int(class_counts[class_index])
                for class_index in range(n_classes)
            },
            "metrics": scored["metrics"],
            "confidence_intervals": intervals,
            "confusion_matrix": scored["confusion_matrix"],
            "normalized_confusion_matrix": scored[
                "normalized_confusion_matrix"
            ],
            "calibration_curve": scored["calibration_curve"],
        }
        roc_curves.extend(scored["roc_curve"])
        pr_curves.extend(scored["pr_curve"])

    return {
        "bootstrap": {
            "unit": "patient",
            "replicates": n_bootstrap,
            "confidence_level": 0.95,
            "interval": "percentile",
            "random_state": random_state,
        },
        "metric_definitions": {
            "multiclass_brier": (
                "Mean per-record sum of squared probability errors across classes."
            ),
            "top_label_ece": (
                "Equal-width-bin expected calibration error of maximum-class "
                "confidence versus accuracy."
            ),
            "macro_roc_auc_ovr": "Unweighted mean of one-vs-rest ROC AUCs.",
            "macro_average_precision_ovr": (
                "Unweighted mean of one-vs-rest average precision scores."
            ),
        },
        "class_names": class_names,
        "scopes": scope_results,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
    }


def export_holdout_diagnostics(diagnostics, output_dir):
    """Write aggregate holdout diagnostics and curve points to CSV/JSON."""
    os.makedirs(output_dir, exist_ok=True)
    output_names = (
        "holdout_diagnostics.json",
        "holdout_diagnostic_metrics.csv",
        "holdout_confusion_matrices.csv",
        "holdout_calibration_curves.csv",
        "holdout_roc_curves.csv",
        "holdout_pr_curves.csv",
    )
    existing = [
        name for name in output_names
        if os.path.exists(os.path.join(output_dir, name))
    ]
    if existing:
        raise FileExistsError(
            "Holdout diagnostic output already exists: "
            f"{existing}. Choose a new diagnostics_output_dir to avoid "
            "overwriting results."
        )

    metric_rows = []
    confusion_rows = []
    calibration_rows = []
    class_names = diagnostics["class_names"]
    for scope, result in diagnostics["scopes"].items():
        for metric_name, value in result["metrics"].items():
            interval = result["confidence_intervals"][metric_name]
            metric_rows.append(
                {
                    "scope": scope,
                    "records": result["records"],
                    "patients": result["patients"],
                    "metric": metric_name,
                    "value": value,
                    "ci_lower": interval["lower"],
                    "ci_upper": interval["upper"],
                    "valid_bootstrap_replicates": interval[
                        "valid_replicates"
                    ],
                    "requested_bootstrap_replicates": interval[
                        "requested_replicates"
                    ],
                }
            )
        for true_index, true_class in enumerate(class_names):
            for predicted_index, predicted_class in enumerate(class_names):
                confusion_rows.append(
                    {
                        "scope": scope,
                        "true_class": true_class,
                        "predicted_class": predicted_class,
                        "count": result["confusion_matrix"][true_index][
                            predicted_index
                        ],
                        "recall_normalized": result[
                            "normalized_confusion_matrix"
                        ][true_index][predicted_index],
                    }
                )
        calibration_rows.extend(result["calibration_curve"])

    pd.DataFrame(metric_rows).to_csv(
        os.path.join(output_dir, "holdout_diagnostic_metrics.csv"), index=False
    )
    pd.DataFrame(confusion_rows).to_csv(
        os.path.join(output_dir, "holdout_confusion_matrices.csv"), index=False
    )
    pd.DataFrame(calibration_rows).to_csv(
        os.path.join(output_dir, "holdout_calibration_curves.csv"), index=False
    )
    pd.DataFrame(diagnostics["roc_curves"]).to_csv(
        os.path.join(output_dir, "holdout_roc_curves.csv"), index=False
    )
    pd.DataFrame(diagnostics["pr_curves"]).to_csv(
        os.path.join(output_dir, "holdout_pr_curves.csv"), index=False
    )
    with open(
        os.path.join(output_dir, "holdout_diagnostics.json"),
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(diagnostics, output_file, indent=2, allow_nan=False)


>>>>>>> TAIMMA
# ============================================================
# Metrics Export
# ============================================================

def metrics_to_row(result, fold=None, model_name=None):
    """Convert evaluation output into a compact DataFrame row."""

    row = {
        "Fold": fold,
        "Model": model_name,
        "Accuracy": result["accuracy"],
        "Balanced Accuracy": result["balanced_accuracy"],
        "Macro Precision": result["macro_precision"],
        "Macro Recall": result["macro_recall"],
        "Macro F1": result["macro_f1"],
    }

    for class_name in CLASS_NAMES:
        row[f"{class_name} Precision"] = result[f"{class_name}_precision"]
        row[f"{class_name} Recall"] = result[f"{class_name}_recall"]
        row[f"{class_name} F1"] = result[f"{class_name}_f1"]

    return row


# ============================================================
# Baseline Evaluation
# ============================================================

def majority_class_baseline_metrics(y_true, class_names=CLASS_NAMES):
    """Evaluate a constant majority-class classifier."""

    y_true = np.asarray(y_true).astype(int)

    counts = np.bincount(
        y_true,
        minlength=len(class_names),
    )

    majority_class = int(np.argmax(counts))
    y_pred = np.full_like(y_true, majority_class)

    result = evaluate_predictions(
        y_true,
        y_pred,
        class_names=class_names,
        verbose=False,
    )

    result["majority_class"] = majority_class
    result["majority_class_name"] = class_names[majority_class]

    return result