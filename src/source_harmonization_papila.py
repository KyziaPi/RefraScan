"""Run a grouped source-ID probe and a PAPILA-only classification benchmark.

Run from the repository root with:
    python -m src.source_harmonization_papila --csv PATH --image-dir PATH
"""

import argparse
from itertools import combinations
import json
import os
import random


SOURCE_CLASS_NAMES = ("AUF-MC", "PAPILA")
PAPILA_CLASS_NAMES = ("Emmetropia", "Myopia", "Hyperopia")
PROBE_IMAGE_SIZE = (224, 224)


def normalize_source_name(value):
    """Map known source labels to stable names and reject unknown sources."""
    normalized = (
        str(value)
        .strip()
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
    )
    if "papila" in normalized:
        return "PAPILA"
    if "auf" in normalized:
        return "AUF-MC"
    raise ValueError(f"Unrecognized data source: {value!r}")


def harmonize_fundus_image(image):
    """Crop the largest visible FOV to a circle and apply LAB luminance CLAHE."""
    import cv2
    import numpy as np

    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a non-empty RGB image with three channels.")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, foreground = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    contours = cv2.findContours(
        foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[-2]

    if contours:
        x, y, width, height = cv2.boundingRect(
            max(contours, key=cv2.contourArea)
        )
        if width > 0 and height > 0:
            center = (x + width / 2.0, y + height / 2.0)
            side = max(width, height)
            image = cv2.getRectSubPix(image, (side, side), center)

    side = min(image.shape[:2])
    image = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
    mask = np.zeros((side, side), dtype=np.uint8)
    cv2.circle(mask, (side // 2, side // 2), max(1, side // 2), 255, -1)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(lab[:, :, 0])
    harmonized = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    harmonized[mask == 0] = 0
    return harmonized


def make_source_probe_split(
    df,
    source_col="data_origin",
    patient_col="ID",
    test_size=0.2,
    random_state=42,
):
    """Make one source-balanced, patient-grouped train/test partition."""
    import numpy as np
    from sklearn.model_selection import GroupShuffleSplit

    if df[[source_col, patient_col]].isna().any().any():
        raise ValueError("Source labels and patient IDs must not be missing.")

    labels = df[source_col].map(normalize_source_name).to_numpy()
    if set(labels) != set(SOURCE_CLASS_NAMES):
        raise ValueError(
            f"Expected both source labels {SOURCE_CLASS_NAMES}; "
            f"found {sorted(set(labels))}."
        )

    groups = df[patient_col].astype(str).to_numpy()
    train_idx, test_idx = next(
        GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        ).split(np.zeros(len(df)), labels, groups)
    )

    for split_name, indices in (("train", train_idx), ("test", test_idx)):
        if set(labels[indices]) != set(SOURCE_CLASS_NAMES):
            raise ValueError(
                f"The grouped source-probe {split_name} split is missing a "
                "source. Adjust the test size or inspect patient/source groups."
            )

    if set(groups[train_idx]).intersection(groups[test_idx]):
        raise RuntimeError("Patient leakage detected in source-probe split.")
    return train_idx, test_idx, labels


def make_papila_splits(
    df,
    patient_col="ID",
    target_col="classification_encoded",
    random_state=42,
):
    """Create patient-grouped 60/20/20 train/validation/test partitions."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    if df[[patient_col, target_col]].isna().any().any():
        raise ValueError("PAPILA patient IDs and labels must not be missing.")

    labels = df[target_col].to_numpy(dtype=int)
    expected_labels = set(range(len(PAPILA_CLASS_NAMES)))
    if set(labels) != expected_labels:
        raise ValueError(
            f"PAPILA data must contain all encoded classes {sorted(expected_labels)}."
        )
    groups = df[patient_col].astype(str).to_numpy()

    outer = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=random_state
    )
    development_idx, test_idx = next(
        outer.split(np.zeros(len(df)), labels, groups)
    )
    inner = StratifiedGroupKFold(
        n_splits=4, shuffle=True, random_state=random_state + 1
    )
    train_rel, val_rel = next(
        inner.split(
            np.zeros(len(development_idx)),
            labels[development_idx],
            groups[development_idx],
        )
    )
    train_idx = development_idx[train_rel]
    val_idx = development_idx[val_rel]

    splits = {"train": train_idx, "validation": val_idx, "test": test_idx}
    for split_name, indices in splits.items():
        if set(labels[indices]) != expected_labels:
            raise ValueError(
                f"PAPILA {split_name} split is missing a class. "
                "Inspect patient-level class distribution before training."
            )

    for (left_name, left_idx), (right_name, right_idx) in combinations(
        splits.items(), 2
    ):
        if set(groups[left_idx]).intersection(groups[right_idx]):
            raise RuntimeError(
                f"Patient leakage detected between {left_name} and {right_name}."
            )
    return splits


def _resize_with_padding(image, target_size):
    import cv2
    import numpy as np

    target_height, target_width = target_size
    height, width = image.shape[:2]
    scale = min(target_width / width, target_height / height)
    resized_width = max(1, int(width * scale))
    resized_height = max(1, int(height * scale))
    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_AREA
    )
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    top = (target_height - resized_height) // 2
    left = (target_width - resized_width) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return canvas


def _extract_probe_features(df, feature_model, preprocess_input, harmonize, batch_size):
    import cv2
    import numpy as np

    features = []
    image_paths = df["full_path"].tolist()
    for start in range(0, len(image_paths), batch_size):
        batch = []
        for image_path in image_paths[start : start + batch_size]:
            image = cv2.imread(image_path)
            if image is None:
                raise FileNotFoundError(f"Could not read fundus image: {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if harmonize:
                image = harmonize_fundus_image(image)
            image = _resize_with_padding(image, PROBE_IMAGE_SIZE)
            batch.append(image)

        model_input = preprocess_input(np.asarray(batch, dtype=np.float32))
        features.append(feature_model.predict(model_input, verbose=0))
    return np.concatenate(features, axis=0)


def _json_default(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON.")


def run_source_probe(df, output_dir, batch_size, random_state):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input

    train_idx, test_idx, labels = make_source_probe_split(
        df, random_state=random_state
    )
    feature_model = ResNet50(
        include_top=False,
        pooling="avg",
        weights="imagenet",
        input_shape=(*PROBE_IMAGE_SIZE, 3),
    )
    rows = []
    predictions = pd.DataFrame(
        {
            "image_path": df.iloc[test_idx]["full_path"].to_numpy(),
            "patient_id": df.iloc[test_idx]["ID"].to_numpy(),
            "source_true": labels[test_idx],
        }
    )

    for mode, use_harmonization in (("raw", False), ("harmonized", True)):
        print(f"Extracting {mode} source-probe features...")
        features = _extract_probe_features(
            df, feature_model, preprocess_input, use_harmonization, batch_size
        )
        classifier = LogisticRegression(max_iter=2000)
        classifier.fit(features[train_idx], labels[train_idx])
        predicted = classifier.predict(features[test_idx])
        positive_class = SOURCE_CLASS_NAMES[1]
        positive_index = list(classifier.classes_).index(positive_class)
        probabilities = classifier.predict_proba(features[test_idx])[
            :, positive_index
        ]

        metrics = {
            "mode": mode,
            "train_records": int(len(train_idx)),
            "test_records": int(len(test_idx)),
            "train_source_counts": pd.Series(labels[train_idx])
            .value_counts()
            .reindex(SOURCE_CLASS_NAMES, fill_value=0)
            .to_dict(),
            "test_source_counts": pd.Series(labels[test_idx])
            .value_counts()
            .reindex(SOURCE_CLASS_NAMES, fill_value=0)
            .to_dict(),
            "accuracy": float(accuracy_score(labels[test_idx], predicted)),
            "balanced_accuracy": float(
                balanced_accuracy_score(labels[test_idx], predicted)
            ),
            "macro_f1": float(
                f1_score(labels[test_idx], predicted, average="macro")
            ),
            "confusion_matrix": confusion_matrix(
                labels[test_idx],
                predicted,
                labels=SOURCE_CLASS_NAMES,
            ).tolist(),
            "roc_auc_papila": float(
                roc_auc_score(labels[test_idx] == positive_class, probabilities)
            ),
        }
        rows.append(metrics)
        predictions[f"{mode}_predicted"] = predicted
        predictions[f"{mode}_papila_probability"] = probabilities

    for metric_name in (
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "roc_auc_papila",
    ):
        rows[1][f"{metric_name}_change_vs_raw"] = (
            rows[1][metric_name] - rows[0][metric_name]
        )

    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, "source_probe_metrics.csv"), index=False
    )
    predictions.to_csv(
        os.path.join(output_dir, "source_probe_predictions.csv"), index=False
    )
    with open(
        os.path.join(output_dir, "source_probe_metrics.json"),
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(rows, output_file, indent=2, default=_json_default)
    return rows


def run_papila_benchmark(
    papila_df,
    output_dir,
    model_name,
    batch_size,
    epochs,
    random_state,
):
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from src.cross_validation import get_input_image_shape
    from src.evaluate import evaluate_model
    from src.models import build_model
    from src.preprocessing import (
        CLASS_NAMES,
        calculate_class_weights,
        create_image_generator,
    )
    from src.train import train_model

    tf.keras.utils.set_random_seed(random_state)
    random.seed(random_state)
    np.random.seed(random_state)

    splits = make_papila_splits(papila_df, random_state=random_state)
    split_frames = {
        name: papila_df.iloc[indices].copy().reset_index(drop=True)
        for name, indices in splits.items()
    }

    model_inputs = {
        "efficientnet": tf.keras.applications.efficientnet.preprocess_input,
        "resnet50": tf.keras.applications.resnet50.preprocess_input,
        "densenet121": tf.keras.applications.densenet.preprocess_input,
    }
    input_shape = get_input_image_shape(model_name)
    preprocess_input = model_inputs[model_name]
    train_df = split_frames["train"]
    val_df = split_frames["validation"]
    test_df = split_frames["test"]

    train_generator = create_image_generator(
        train_df,
        batch_size=batch_size,
        target_size=input_shape[:2],
        augment=True,
        preprocess_fn=preprocess_input,
        shuffle=True,
    )
    val_generator = create_image_generator(
        val_df,
        batch_size=batch_size,
        target_size=input_shape[:2],
        preprocess_fn=preprocess_input,
        shuffle=False,
    )
    model = build_model(
        model_name=model_name,
        input_image_shape=input_shape,
        num_classes=len(CLASS_NAMES),
        dropout_rate=0.4,
        use_metadata=False,
    )
    model_path = os.path.join(output_dir, f"papila_only_{model_name}.keras")
    history = train_model(
        model=model,
        train_ds=train_generator,
        val_ds=val_generator,
        epochs=epochs,
        steps_per_epoch=int(np.ceil(len(train_df) / batch_size)),
        validation_steps=int(np.ceil(len(val_df) / batch_size)),
        save_path=model_path,
        class_weight=calculate_class_weights(train_df, "classification_encoded"),
    )

    test_generator = create_image_generator(
        test_df,
        batch_size=batch_size,
        target_size=input_shape[:2],
        preprocess_fn=preprocess_input,
        shuffle=False,
    )
    result = evaluate_model(
        model=model,
        test_ds=test_generator,
        y_true=test_df["classification_encoded"].to_numpy(),
        steps=int(np.ceil(len(test_df) / batch_size)),
        class_names=CLASS_NAMES,
    )

    predictions = pd.DataFrame(
        {
            "patient_id": test_df["ID"].to_numpy(),
            "image_path": test_df["full_path"].to_numpy(),
            "true_label": [CLASS_NAMES[int(label)] for label in result["y_true"]],
            "predicted_label": [
                CLASS_NAMES[int(label)] for label in result["y_pred"]
            ],
        }
    )
    for class_index, class_name in enumerate(CLASS_NAMES):
        predictions[f"probability_{class_name}"] = result["y_pred_probs"][
            :, class_index
        ]
    predictions.to_csv(
        os.path.join(output_dir, "papila_only_test_predictions.csv"), index=False
    )

    split_summary = {}
    for name, frame in split_frames.items():
        split_summary[name] = {
            "records": int(len(frame)),
            "patients": int(frame["ID"].nunique()),
            "class_counts": {
                CLASS_NAMES[int(label)]: int(count)
                for label, count in frame["classification_encoded"]
                .value_counts()
                .sort_index()
                .items()
            },
        }
    report_metrics = {
        key: value
        for key, value in result.items()
        if not key.startswith("y_")
    }
    report = {
        "model": model_name,
        "random_state": random_state,
        "model_path": model_path,
        "splits": split_summary,
        "metrics": report_metrics,
        "training_history": history.history,
    }
    with open(
        os.path.join(output_dir, "papila_only_test_metrics.json"),
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(report, output_file, indent=2, default=_json_default)
    return report


def run_experiment(args):
    import pandas as pd
    from src.preprocessing import encode_target, load_and_clean_data

    os.makedirs(args.output_dir, exist_ok=True)
    df = load_and_clean_data(args.csv, args.image_dir)
    required_columns = {"data_origin", "ID", "classification"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )
    missing_images = [
        path for path in df["full_path"] if not os.path.isfile(path)
    ]
    if missing_images:
        examples = ", ".join(missing_images[:5])
        raise FileNotFoundError(
            f"{len(missing_images)} dataset images are missing; examples: {examples}"
        )

    df["normalized_source"] = df["data_origin"].map(normalize_source_name)
    print("Source counts:")
    print(df["normalized_source"].value_counts().to_string())

    print("\nRunning patient-grouped source-ID probe...")
    probe_rows = run_source_probe(
        df, args.output_dir, args.batch_size, args.random_state
    )

    papila_df = df.loc[df["normalized_source"] == "PAPILA"].copy()
    papila_df = encode_target(papila_df)
    print(
        f"\nRunning PAPILA-only {args.model} benchmark "
        f"({len(papila_df)} images)..."
    )
    papila_report = run_papila_benchmark(
        papila_df,
        args.output_dir,
        args.model,
        args.batch_size,
        args.epochs,
        args.random_state,
    )

    print("\nSource-probe metrics:")
    print(pd.DataFrame(probe_rows).to_string(index=False))
    print("\nPAPILA-only holdout metrics:")
    for key in ("accuracy", "balanced_accuracy", "macro_f1"):
        print(f"{key}: {papila_report['metrics'][key]:.4f}")
    print(f"\nArtifacts written to: {os.path.abspath(args.output_dir)}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare raw vs FOV-cropped/CLAHE source-ID probes, then train and "
            "evaluate a patient-grouped PAPILA-only three-class benchmark."
        )
    )
    parser.add_argument(
        "--csv", required=True, help="Path to RefraScan_dataset.csv"
    )
    parser.add_argument(
        "--image-dir", required=True, help="Directory containing fundus images"
    )
    parser.add_argument("--output-dir", default="artifacts/source_papila")
    parser.add_argument(
        "--model",
        choices=("efficientnet", "resnet50", "densenet121"),
        default="resnet50",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    run_experiment(args)


if __name__ == "__main__":
    main()
