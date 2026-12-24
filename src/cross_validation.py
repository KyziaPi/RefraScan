# src/cross_validation.py
<<<<<<< HEAD
import os
import math
import numpy as np
import pandas as pd
=======
import json
import math
import os
import random
import uuid
from itertools import combinations

import numpy as np
import pandas as pd
import tensorflow as tf
>>>>>>> TAIMMA
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit

from src.preprocessing import (
    CLASS_NAMES,
<<<<<<< HEAD
    calculate_class_weights,
=======
    IMAGE_SOURCE_CAMERAS,
    IMAGE_HARMONIZATION_METHODS,
    calculate_class_weights,
    create_age_generator,
>>>>>>> TAIMMA
    create_image_generator,
    create_multimodal_generator,
    scale_age_feature,
)
from src.models import build_model, set_fine_tuning
from src.train import train_model
<<<<<<< HEAD
from src.evaluate import evaluate_model, metrics_to_row
=======
from src.evaluate import (
    evaluate_holdout_diagnostics,
    evaluate_model,
    export_holdout_diagnostics,
    metrics_to_row,
)
>>>>>>> TAIMMA


RANDOM_STATE = 42

MODEL_INPUT_SHAPES = {
<<<<<<< HEAD
=======
    "age": (1,),
>>>>>>> TAIMMA
    "efficientnet": (300, 300, 3),
    "resnet50": (224, 224, 3),
    "densenet121": (224, 224, 3),
}


def get_input_image_shape(model_name):
    model_name = model_name.lower()

    if model_name not in MODEL_INPUT_SHAPES:
        raise ValueError(
            f"Unknown model name: {model_name}. "
            f"Choose from {list(MODEL_INPUT_SHAPES.keys())}."
        )

    return MODEL_INPUT_SHAPES[model_name]


<<<<<<< HEAD
=======
def _is_age_model(model_name):
    return str(model_name).lower() == "age"


def _split_inner_validation(
    outer_train_df,
    patient_col,
    target_col,
    n_splits,
    random_state,
):
    """Split outer-training records into patient-disjoint inner train/validation."""
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    train_idx, val_idx = next(
        splitter.split(
            outer_train_df,
            y=outer_train_df[target_col],
            groups=outer_train_df[patient_col],
        )
    )
    inner_train_df = (
        outer_train_df.iloc[train_idx].copy().reset_index(drop=True)
    )
    inner_val_df = outer_train_df.iloc[val_idx].copy().reset_index(drop=True)

    overlap = set(inner_train_df[patient_col]) & set(inner_val_df[patient_col])
    if overlap:
        raise RuntimeError(
            f"Patient leakage detected in inner split: {sorted(overlap)}"
        )

    expected_classes = set(range(len(CLASS_NAMES)))
    missing_outer_classes = expected_classes - set(
        outer_train_df[target_col].unique()
    )
    if missing_outer_classes:
        raise ValueError(
            "The outer training split is missing classes "
            f"{sorted(missing_outer_classes)}; reduce outer_splits or inspect "
            "patient-level class counts."
        )
    for split_name, split_df in (
        ("inner training", inner_train_df),
        ("inner validation", inner_val_df),
    ):
        missing_classes = expected_classes - set(split_df[target_col].unique())
        if missing_classes:
            raise ValueError(
                f"The {split_name} split is missing classes "
                f"{sorted(missing_classes)}; reduce inner_splits or inspect "
                "patient-level class counts."
            )
    return inner_train_df, inner_val_df


def _set_fold_seed(seed):
    """Reset Python, NumPy, and TensorFlow RNGs for a reproducible model fold."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


>>>>>>> TAIMMA
def split_holdout_test(
    df,
    patient_col="ID",
    target_col="classification_encoded",
    test_size=0.15,
    random_state=42,
):
    """
    Create an untouched patient-level holdout set.

    The split is performed at the patient level so that both eyes
    belonging to the same patient remain in the same partition.

    Note:
    We intentionally do NOT assign one target label to each patient
    because a patient's two eyes may have different refractive-error
    classifications.
    """

    from sklearn.model_selection import GroupShuffleSplit

    # ---------------------------------------------------------------
    # Patient-level group split
    # ---------------------------------------------------------------
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )

    train_indices, holdout_indices = next(
        splitter.split(
            df,
            groups=df[patient_col]
        )
    )

    development_df = (
        df.iloc[train_indices]
        .copy()
        .reset_index(drop=True)
    )

    holdout_df = (
        df.iloc[holdout_indices]
        .copy()
        .reset_index(drop=True)
    )

    # ---------------------------------------------------------------
    # Verify there is absolutely no patient overlap
    # ---------------------------------------------------------------
    development_patients = set(
        development_df[patient_col]
    )

    holdout_patients = set(
        holdout_df[patient_col]
    )

    overlap = development_patients.intersection(
        holdout_patients
    )

    if overlap:
        raise ValueError(
            f"Patient leakage detected! "
            f"{len(overlap)} patients appear in both development "
            f"and holdout sets."
        )

    # ---------------------------------------------------------------
    # Report split information
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PATIENT-LEVEL HOLDOUT SPLIT")
    print("=" * 70)

    print(
        f"Development records : {len(development_df):,}"
    )

    print(
        f"Holdout records     : {len(holdout_df):,}"
    )

    print(
        f"Development patients: "
        f"{development_df[patient_col].nunique():,}"
    )

    print(
        f"Holdout patients    : "
        f"{holdout_df[patient_col].nunique():,}"
    )

    print(
        f"Patient overlap     : {len(overlap)}"
    )

    print(
        "\nThe holdout set is now untouched and will not be used "
        "for architecture/model selection."
    )

    return development_df, holdout_df


def _build_generators(
    train_df,
    val_df,
    preprocess_input,
    batch_size,
    target_size,
    use_metadata=False,
    metadata_cols=None,
<<<<<<< HEAD
):
    """Build training and validation generators using identical image rules."""
    if use_metadata:
=======
    image_harmonization="fov_clahe",
):
    """Build training and validation generators using identical image rules."""
    if use_metadata and metadata_cols == ["age_scaled"]:
        train_gen = create_age_generator(
            train_df,
            batch_size=batch_size,
            age_col="age_scaled",
            shuffle=True,
        )
        val_gen = create_age_generator(
            val_df,
            batch_size=batch_size,
            age_col="age_scaled",
            shuffle=False,
        )
    elif use_metadata:
>>>>>>> TAIMMA
        train_gen = create_multimodal_generator(
            train_df,
            metadata_cols=metadata_cols,
            batch_size=batch_size,
            target_size=target_size,
            augment=True,
            preprocess_fn=preprocess_input,
            shuffle=True,
<<<<<<< HEAD
=======
            harmonization=image_harmonization,
>>>>>>> TAIMMA
        )
        val_gen = create_multimodal_generator(
            val_df,
            metadata_cols=metadata_cols,
            batch_size=batch_size,
            target_size=target_size,
            augment=False,
            preprocess_fn=preprocess_input,
            shuffle=False,
<<<<<<< HEAD
=======
            harmonization=image_harmonization,
>>>>>>> TAIMMA
        )
    else:
        train_gen = create_image_generator(
            train_df,
            batch_size=batch_size,
            target_size=target_size,
            augment=True,
            preprocess_fn=preprocess_input,
            shuffle=True,
<<<<<<< HEAD
=======
            harmonization=image_harmonization,
>>>>>>> TAIMMA
        )
        val_gen = create_image_generator(
            val_df,
            batch_size=batch_size,
            target_size=target_size,
            augment=False,
            preprocess_fn=preprocess_input,
            shuffle=False,
<<<<<<< HEAD
=======
            harmonization=image_harmonization,
>>>>>>> TAIMMA
        )

    return train_gen, val_gen


def _build_test_generator(
    test_df,
    preprocess_input,
    batch_size,
    target_size,
    use_metadata=False,
    metadata_cols=None,
<<<<<<< HEAD
):
    """Create a deterministic holdout generator for the final evaluation only."""
=======
    image_harmonization="fov_clahe",
):
    """Create a deterministic holdout generator for the final evaluation only."""
    if use_metadata and metadata_cols == ["age_scaled"]:
        return create_age_generator(
            test_df,
            batch_size=batch_size,
            age_col="age_scaled",
            shuffle=False,
        )
>>>>>>> TAIMMA
    if use_metadata:
        return create_multimodal_generator(
            test_df,
            metadata_cols=metadata_cols,
            batch_size=batch_size,
            target_size=target_size,
            augment=False,
            preprocess_fn=preprocess_input,
            shuffle=False,
<<<<<<< HEAD
=======
            harmonization=image_harmonization,
>>>>>>> TAIMMA
        )

    return create_image_generator(
        test_df,
        batch_size=batch_size,
        target_size=target_size,
        augment=False,
        preprocess_fn=preprocess_input,
        shuffle=False,
<<<<<<< HEAD
=======
        harmonization=image_harmonization,
>>>>>>> TAIMMA
    )


def _print_summary(results_df, title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(results_df.to_string(index=False))

    for metric in ["Macro F1", "Balanced Accuracy", "Macro Precision", "Macro Recall", "Accuracy"]:
        print(
            f"{metric:<20}: "
            f"{results_df[metric].mean():.4f} ± {results_df[metric].std(ddof=0):.4f}"
        )


def run_cross_validation(
    df,
    model_name="efficientnet",
    preprocess_input=None,
    patient_col="ID",
    target_col="classification_encoded",
    n_splits=10,
    batch_size=16,
    epochs=30,
    learning_rate=1e-4,
    use_metadata=False,
    metadata_cols=None,
    output_dir="artifacts",
    fine_tune=False,
    fine_tune_layers=30,
    fine_tune_epochs=15,
    fine_tune_learning_rate=1e-5,
    fine_tune_stages=None,
<<<<<<< HEAD
):
    """
    Run the controlled development-data experiment.

    IMPORTANT: this function evaluates only validation folds. The 15% holdout
    is returned separately and is never used to select a model or hyperparameter.
    """
    if preprocess_input is None:
        raise ValueError("A backbone-specific preprocess_input function is required.")
=======
    save_checkpoints=True,
    inner_splits=5,
    random_state=RANDOM_STATE,
    image_harmonization="fov_clahe",
):
    """
    Run patient-grouped nested cross-validation on development data.

    Each outer training fold is split again by patient for early stopping.
    Outer validation folds are used only for evaluation. The untouched 15%
    holdout remains separate and is not used for model selection.
    """
    if preprocess_input is None and not _is_age_model(model_name):
        raise ValueError("A backbone-specific preprocess_input function is required.")
    if inner_splits < 2:
        raise ValueError("inner_splits must be at least 2.")
    if image_harmonization not in IMAGE_HARMONIZATION_METHODS:
        raise ValueError(
            f"Unknown image_harmonization {image_harmonization!r}; choose from "
            f"{IMAGE_HARMONIZATION_METHODS}."
        )
>>>>>>> TAIMMA

    input_image_shape = get_input_image_shape(model_name)

    # Ensure experiment artifacts directory exists
    os.makedirs(output_dir, exist_ok=True)

<<<<<<< HEAD
    if use_metadata and metadata_cols is None:
=======
    if _is_age_model(model_name):
        use_metadata = True
        metadata_cols = ["age_scaled"]
    elif use_metadata and metadata_cols is None:
>>>>>>> TAIMMA
        raise ValueError("metadata_cols must be provided when use_metadata=True.")

    # -------------------------------------------------------------------------
    # 1. Isolate the untouched 15% holdout BEFORE cross-validation.
    # -------------------------------------------------------------------------
    development_df, holdout_df = split_holdout_test(
        df,
        patient_col=patient_col,
        target_col=target_col,
    )

    # -------------------------------------------------------------------------
<<<<<<< HEAD
    # 2. Ten-fold Stratified Group CV on the remaining 85%.
=======
    # 2. Stratified patient-grouped outer CV on the remaining 85%.
>>>>>>> TAIMMA
    # -------------------------------------------------------------------------
    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
<<<<<<< HEAD
        random_state=RANDOM_STATE,
=======
        random_state=random_state,
>>>>>>> TAIMMA
    )

    fold_rows = []
    fold_models = []

    print("\n" + "=" * 70)
<<<<<<< HEAD
    print(f"{model_name.upper()} | {'IMAGE + AGE' if use_metadata else 'IMAGE ONLY'}")
=======
    print(
        f"{model_name.upper()} | "
        f"{'AGE ONLY' if _is_age_model(model_name) else ('IMAGE + AGE' if use_metadata else 'IMAGE ONLY')}"
    )
>>>>>>> TAIMMA
    print(f"{n_splits}-FOLD STRATIFIED GROUP CROSS-VALIDATION")
    print("=" * 70)

    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(
            development_df,
            y=development_df[target_col],
            groups=development_df[patient_col],
        ),
        start=1,
    ):
        print(f"\n--- Fold {fold}/{n_splits} ---")
<<<<<<< HEAD

        train_df = development_df.iloc[train_idx].copy().reset_index(drop=True)
        val_df = development_df.iloc[val_idx].copy().reset_index(drop=True)

        # Explicit leakage check for this fold.
        train_patients = set(train_df[patient_col])
        val_patients = set(val_df[patient_col])
=======
        
        fold_csv = os.path.join(
            output_dir,
            f"{model_name}_seed_{random_state}_fold_{fold}_metrics.csv",
        )
        if os.path.isfile(fold_csv):
            print(f"Skipping Fold {fold}/{n_splits} (already saved at {fold_csv})")
            fold_rows.append(pd.read_csv(fold_csv).iloc[0].to_dict())
            fold_models.append(None)
            continue

        outer_train_df = (
            development_df.iloc[train_idx].copy().reset_index(drop=True)
        )
        outer_val_df = (
            development_df.iloc[val_idx].copy().reset_index(drop=True)
        )
        missing_outer_classes = set(range(len(CLASS_NAMES))) - set(
            outer_val_df[target_col].unique()
        )
        if missing_outer_classes:
            raise ValueError(
                f"Outer validation fold {fold} is missing classes "
                f"{sorted(missing_outer_classes)}; reduce n_splits or inspect "
                "patient-level class counts."
            )

        # Explicit leakage check for this fold.
        train_patients = set(outer_train_df[patient_col])
        val_patients = set(outer_val_df[patient_col])
>>>>>>> TAIMMA
        overlap = train_patients & val_patients
        if overlap:
            raise RuntimeError(f"Patient leakage detected in fold {fold}: {overlap}")

<<<<<<< HEAD
        # Age is fitted ONLY on the training fold when it is part of the ablation.
        if use_metadata:
            train_df, val_df = scale_age_feature(
                train_df,
                val_df,
                age_col="age",
                scaler_save_path=os.path.join(
                    output_dir, f"{model_name}_fold_{fold}_age_scaler.joblib"
=======
        fold_seed = int((random_state * 1009 + fold) % (2**32 - 1))
        tf.keras.backend.clear_session()
        _set_fold_seed(fold_seed)

        # Early stopping sees only an inner validation split. The outer fold is
        # retained for a single evaluation after all training stages complete.
        train_df, val_df = _split_inner_validation(
            outer_train_df,
            patient_col=patient_col,
            target_col=target_col,
            n_splits=inner_splits,
            random_state=fold_seed,
        )

        # Fit metadata transforms on inner training data only, then apply them
        # to inner validation and outer evaluation records.
        if use_metadata:
            train_df, val_df, outer_val_df = scale_age_feature(
                train_df,
                val_df,
                test_df=outer_val_df,
                age_col="age",
                scaler_save_path=os.path.join(
                    output_dir,
                    f"{model_name}_seed_{random_state}_fold_{fold}_age_scaler.joblib",
>>>>>>> TAIMMA
                ),
            )

        # Class weights are calculated from the training fold only. We do not
        # simultaneously use the old class-balanced sampler; this keeps the
        # imbalance strategy controlled and reproducible.
        class_weights = calculate_class_weights(train_df, target_col)

        train_gen, val_gen = _build_generators(
            train_df,
            val_df,
            preprocess_input,
            batch_size,
            target_size=input_image_shape[:2],
            use_metadata=use_metadata,
            metadata_cols=metadata_cols,
<<<<<<< HEAD
=======
            image_harmonization=image_harmonization,
>>>>>>> TAIMMA
        )

        train_steps = math.ceil(len(train_df) / batch_size)
        val_steps = math.ceil(len(val_df) / batch_size)

        model = build_model(
            model_name=model_name,
            input_image_shape=input_image_shape,
            num_metadata_features=len(metadata_cols or []),
            num_classes=3,
            dropout_rate=0.4,
            use_metadata=use_metadata,
        )

<<<<<<< HEAD
        frozen_path = os.path.join(
            output_dir, f"{model_name}_{'age' if use_metadata else 'image'}_fold_{fold}_frozen.keras"
        )
=======
        if save_checkpoints:
            frozen_name = (
                f"{model_name}_{'age' if use_metadata else 'image'}_"
                f"seed_{random_state}_fold_{fold}_frozen.keras"
            )
        else:
            frozen_name = f".tmp_{uuid.uuid4().hex}_frozen.keras"
        frozen_path = os.path.join(output_dir, frozen_name)
>>>>>>> TAIMMA

        # ---------------------------------------------------------------------
        # 3. Train the frozen-backbone model first.
        # ---------------------------------------------------------------------
        train_model(
            model=model,
            train_ds=train_gen,
            val_ds=val_gen,
            epochs=epochs,
            learning_rate=learning_rate,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            save_path=frozen_path,
            class_weight=class_weights,
        )

<<<<<<< HEAD
=======
        if not save_checkpoints and os.path.isfile(frozen_path):
            os.remove(frozen_path)
>>>>>>> TAIMMA

        # ---------------------------------------------------------------------
        # 4. Optional controlled fine-tuning of upper backbone layers.
        # ---------------------------------------------------------------------
<<<<<<< HEAD
        if fine_tune:
=======
        if fine_tune and not _is_age_model(model_name):
>>>>>>> TAIMMA
            # Progressive fine-tuning: begin with a small number of upper
            # layers, then expand the trainable region while keeping the
            # learning rate low. The exact stages are fixed before training.
            stages = fine_tune_stages or [fine_tune_layers]
<<<<<<< HEAD
            saved_path = frozen_path
=======
            saved_path = frozen_path if save_checkpoints else None
>>>>>>> TAIMMA

            for stage_number, trainable_layers in enumerate(stages, start=1):
                print(
                    f"\nFine-tuning stage {stage_number}: "
                    f"upper {trainable_layers} backbone layers..."
                )
                set_fine_tuning(
                    model, model_name, trainable_layers=trainable_layers
                )

<<<<<<< HEAD
                fine_path = os.path.join(
                    output_dir,
                    f"{model_name}_{'age' if use_metadata else 'image'}_fold_{fold}_stage_{stage_number}.keras",
                )
=======
                if save_checkpoints:
                    fine_name = (
                        f"{model_name}_{'age' if use_metadata else 'image'}_"
                        f"seed_{random_state}_fold_{fold}_stage_{stage_number}.keras"
                    )
                else:
                    fine_name = f".tmp_{uuid.uuid4().hex}_stage_{stage_number}.keras"
                fine_path = os.path.join(output_dir, fine_name)
>>>>>>> TAIMMA

                # Recreate the finite validation generator for each fine-tuning
                # stage because a finite generator is consumed by model.fit().
                _, stage_val_gen = _build_generators(
                    train_df,
                    val_df,
                    preprocess_input,
                    batch_size,
                    target_size=input_image_shape[:2],
                    use_metadata=use_metadata,
                    metadata_cols=metadata_cols,
<<<<<<< HEAD
=======
                    image_harmonization=image_harmonization,
>>>>>>> TAIMMA
                )

                train_model(
                    model=model,
                    train_ds=train_gen,
                    val_ds=stage_val_gen,
                    epochs=fine_tune_epochs,
                    learning_rate=fine_tune_learning_rate,
                    steps_per_epoch=train_steps,
                    validation_steps=val_steps,
                    save_path=fine_path,
                    class_weight=class_weights,
                )
<<<<<<< HEAD
                saved_path = fine_path
        else:
            saved_path = frozen_path

        # ---------------------------------------------------------------------
        # 5. Validation is the ONLY evaluation used during model selection.
        # ---------------------------------------------------------------------
        # Recreate validation generator so evaluation starts at the first
        # validation record rather than at the generator's previous state.
        eval_val_gen = (
            create_multimodal_generator(
                val_df,
=======
                if save_checkpoints:
                    saved_path = fine_path
                elif os.path.isfile(fine_path):
                    os.remove(fine_path)
        else:
            saved_path = frozen_path if save_checkpoints else None

        # ---------------------------------------------------------------------
        # 5. Evaluate the outer fold only after training and early stopping.
        # ---------------------------------------------------------------------
        # This outer fold has not influenced optimization or early stopping.
        eval_val_gen = (
            create_age_generator(
                outer_val_df,
                batch_size=batch_size,
                age_col="age_scaled",
                shuffle=False,
            )
            if _is_age_model(model_name)
            else create_multimodal_generator(
                outer_val_df,
>>>>>>> TAIMMA
                metadata_cols=metadata_cols,
                batch_size=batch_size,
                target_size=input_image_shape[:2],
                augment=False,
                preprocess_fn=preprocess_input,
                shuffle=False,
<<<<<<< HEAD
            )
            if use_metadata
            else create_image_generator(
                val_df,
=======
                harmonization=image_harmonization,
            )
            if use_metadata
            else create_image_generator(
                outer_val_df,
>>>>>>> TAIMMA
                batch_size=batch_size,
                target_size=input_image_shape[:2],
                augment=False,
                preprocess_fn=preprocess_input,
                shuffle=False,
<<<<<<< HEAD
=======
                harmonization=image_harmonization,
>>>>>>> TAIMMA
            )
        )

        val_result = evaluate_model(
            model=model,
            test_ds=eval_val_gen,
<<<<<<< HEAD
            y_true=val_df[target_col].values,
            steps=val_steps,
            class_names=CLASS_NAMES,
        )
        fold_rows.append(metrics_to_row(val_result, fold=fold, model_name=model_name))
=======
            y_true=outer_val_df[target_col].values,
            steps=math.ceil(len(outer_val_df) / batch_size),
            class_names=CLASS_NAMES,
        )
        fold_row = metrics_to_row(
            val_result, fold=fold, model_name=model_name
        )
        fold_row["Seed"] = random_state
        fold_row["Fold Seed"] = fold_seed
        fold_row["Inner Train Records"] = len(train_df)
        fold_row["Inner Validation Records"] = len(val_df)
        fold_row["Outer Validation Records"] = len(outer_val_df)
        fold_row["Image Harmonization"] = image_harmonization
        pd.DataFrame([fold_row]).to_csv(fold_csv, index=False)
        fold_rows.append(fold_row)
>>>>>>> TAIMMA
        fold_models.append(saved_path)

    results_df = pd.DataFrame(fold_rows)
    _print_summary(
        results_df,
<<<<<<< HEAD
        f"{model_name.upper()} | {'IMAGE + AGE' if use_metadata else 'IMAGE ONLY'} CV SUMMARY",
=======
        f"{model_name.upper()} | "
        f"{'AGE ONLY' if _is_age_model(model_name) else ('IMAGE + AGE' if use_metadata else 'IMAGE ONLY')} CV SUMMARY",
>>>>>>> TAIMMA
    )

    return {
        "development_df": development_df,
        "holdout_df": holdout_df,
        "fold_results": results_df,
        "fold_model_paths": fold_models,
    }


<<<<<<< HEAD
=======
def paired_seed_level_tests(
    fold_results,
    model_names,
    metrics=("Macro F1", "Balanced Accuracy"),
):
    """Compare models with paired Wilcoxon tests on per-seed CV means.

    Every model must have scores for the same seeds. Folds are averaged within
    each seed first, so repeated folds are not treated as independent samples.
    P-values are Holm-adjusted across all requested model/metric comparisons.
    """
    from scipy.stats import wilcoxon

    required_columns = {"Seed", "Fold", "Model", *metrics}
    missing_columns = required_columns - set(fold_results.columns)
    if missing_columns:
        raise ValueError(
            f"Fold results are missing columns: {sorted(missing_columns)}"
        )

    model_names = list(model_names)
    if len(model_names) < 2:
        raise ValueError("At least two models are required for paired tests.")
    if len(set(model_names)) != len(model_names):
        raise ValueError("Model names for paired tests must be unique.")
    if fold_results.duplicated(["Seed", "Fold", "Model"]).any():
        raise ValueError("Duplicate seed/fold/model result rows were found.")
    if fold_results[list(metrics)].isna().any().any():
        raise ValueError("Missing metric values prevent paired testing.")

    fold_sets = fold_results.groupby(["Seed", "Model"])["Fold"].agg(
        lambda values: frozenset(values)
    )
    expected_groups = {
        (seed, model_name)
        for seed in fold_results["Seed"].unique()
        for model_name in model_names
    }
    if set(fold_sets.index) != expected_groups:
        raise ValueError("Every model must have results for every seed.")
    for seed in fold_results["Seed"].unique():
        reference_folds = fold_sets.loc[(seed, model_names[0])]
        for model_name in model_names[1:]:
            if fold_sets.loc[(seed, model_name)] != reference_folds:
                raise ValueError(
                    f"Models do not share the same outer folds for seed {seed}."
                )

    records = []
    expected_seeds = set(fold_results["Seed"].unique())
    for metric in metrics:
        seed_means = fold_results.pivot_table(
            index="Seed",
            columns="Model",
            values=metric,
            aggfunc="mean",
        )
        missing_models = set(model_names) - set(seed_means.columns)
        if missing_models:
            raise ValueError(
                f"No {metric!r} results found for models: "
                f"{sorted(missing_models)}"
            )

        for model_a, model_b in combinations(model_names, 2):
            paired = seed_means[[model_a, model_b]].dropna()
            if len(paired) < 2 or set(paired.index) != expected_seeds:
                raise ValueError(
                    f"Every model must have complete paired results for at "
                    f"least two seeds ({metric}: {model_a} vs {model_b})."
                )
            values_a = paired[model_a].to_numpy(dtype=float)
            values_b = paired[model_b].to_numpy(dtype=float)
            differences = values_b - values_a
            if not np.isfinite(differences).all():
                raise ValueError(f"Non-finite {metric} values prevent testing.")

            if np.allclose(differences, 0.0):
                statistic, p_value = 0.0, 1.0
            else:
                test_result = wilcoxon(
                    values_a,
                    values_b,
                    zero_method="wilcox",
                    alternative="two-sided",
                )
                statistic = float(test_result.statistic)
                p_value = float(test_result.pvalue)

            records.append(
                {
                    "Metric": metric,
                    "Test": "Wilcoxon signed-rank (two-sided)",
                    "Model A": model_a,
                    "Model B": model_b,
                    "Paired seeds": int(len(paired)),
                    "Mean A": float(values_a.mean()),
                    "Mean B": float(values_b.mean()),
                    "Mean difference (B - A)": float(differences.mean()),
                    "Median difference (B - A)": float(np.median(differences)),
                    "B wins": int(np.count_nonzero(differences > 0)),
                    "Wilcoxon statistic": statistic,
                    "p-value": p_value,
                }
            )

    ordered_indices = sorted(
        range(len(records)), key=lambda index: records[index]["p-value"]
    )
    previous_adjusted = 0.0
    comparison_count = len(records)
    for rank, record_index in enumerate(ordered_indices):
        adjusted = min(
            1.0,
            (comparison_count - rank) * records[record_index]["p-value"],
        )
        previous_adjusted = max(previous_adjusted, adjusted)
        records[record_index]["Holm-adjusted p-value"] = previous_adjusted

    return pd.DataFrame(records)


def run_seeded_model_comparison(
    df,
    preprocess_by_model,
    model_names=("age", "efficientnet", "resnet50", "densenet121"),
    seeds=(42, 43, 44, 45, 46),
    output_dir="artifacts/nested_cv_comparison",
    n_splits=5,
    inner_splits=5,
    batch_size=16,
    epochs=30,
    learning_rate=1e-4,
    fine_tune_stages=(10, 30),
    fine_tune_epochs=15,
    fine_tune_learning_rate=1e-5,
    use_metadata=False,
    metadata_cols=None,
    patient_col="ID",
    target_col="classification_encoded",
    save_checkpoints=False,
    image_harmonization="fov_clahe",
):
    """Run nested CV with identical folds, seeds, and fine-tuning for each CNN.

    The 15% holdout remains fixed at ``RANDOM_STATE`` across these runs and is
    never used in model selection. Outer-fold predictions are the reported
    evaluation. Fine-tuning uses the same progressive layer schedule and
    training settings for each architecture.
    """
    model_names = tuple(model_names)
    seeds = tuple(int(seed) for seed in seeds)
    if len(model_names) < 2 or len(set(model_names)) != len(model_names):
        raise ValueError("Provide at least two distinct model_names.")
    unsupported_models = set(model_names) - set(MODEL_INPUT_SHAPES)
    if unsupported_models:
        raise ValueError(
            f"Unsupported models: {sorted(unsupported_models)}. "
            f"Choose from {list(MODEL_INPUT_SHAPES)}."
        )
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least two unique random seeds.")
    if not fine_tune_stages or any(layer_count <= 0 for layer_count in fine_tune_stages):
        raise ValueError("fine_tune_stages must contain positive layer counts.")
    if image_harmonization not in IMAGE_HARMONIZATION_METHODS:
        raise ValueError(
            f"Unknown image_harmonization {image_harmonization!r}; choose from "
            f"{IMAGE_HARMONIZATION_METHODS}."
        )
    if preprocess_by_model is None:
        preprocess_by_model = {}

    missing_preprocessors = (
        set(model_names) - {"age"} - set(preprocess_by_model)
    )
    if missing_preprocessors:
        raise ValueError(
            f"Missing preprocessors for models: {sorted(missing_preprocessors)}"
        )

    os.makedirs(output_dir, exist_ok=True)
    result_frames = []
    for seed in seeds:
        for model_name in model_names:
            model_output_dir = os.path.join(
                output_dir, f"seed_{seed}", model_name
            )
            result = run_cross_validation(
                df,
                model_name=model_name,
                preprocess_input=(
                    None
                    if _is_age_model(model_name)
                    else preprocess_by_model[model_name]
                ),
                patient_col=patient_col,
                target_col=target_col,
                n_splits=n_splits,
                inner_splits=inner_splits,
                random_state=seed,
                batch_size=batch_size,
                epochs=epochs,
                learning_rate=learning_rate,
                use_metadata=use_metadata,
                metadata_cols=metadata_cols,
                output_dir=model_output_dir,
                fine_tune=True,
                fine_tune_stages=list(fine_tune_stages),
                fine_tune_epochs=fine_tune_epochs,
                fine_tune_learning_rate=fine_tune_learning_rate,
                save_checkpoints=save_checkpoints,
                image_harmonization=image_harmonization,
            )
            result_frames.append(result["fold_results"])

    fold_results = pd.concat(result_frames, ignore_index=True)
    summary_metrics = ("Macro F1", "Balanced Accuracy", "Accuracy")
    summary = fold_results.groupby("Model")[list(summary_metrics)].agg(
        ["mean", "std"]
    )
    summary.columns = [
        f"{metric} {statistic}" for metric, statistic in summary.columns
    ]
    summary.to_csv(os.path.join(output_dir, "nested_cv_summary.csv"))
    fold_results.to_csv(
        os.path.join(output_dir, "nested_cv_fold_metrics.csv"), index=False
    )

    paired_tests = paired_seed_level_tests(
        fold_results,
        model_names=model_names,
    )
    paired_tests.to_csv(
        os.path.join(output_dir, "nested_cv_paired_tests.csv"), index=False
    )
    print("\nSeed-level paired Wilcoxon tests (Holm-adjusted):")
    print(paired_tests.to_string(index=False))

    config = {
        "model_names": list(model_names),
        "seeds": list(seeds),
        "outer_splits": n_splits,
        "inner_splits": inner_splits,
        "fine_tuning": {
            "enabled": True,
            "trainable_layer_stages": list(fine_tune_stages),
            "epochs_per_stage": fine_tune_epochs,
            "learning_rate": fine_tune_learning_rate,
        },
        "loss": "SparseCategoricalFocalLoss(gamma=2.0) with inner-train class weights",
        "early_stopping": {
            "monitor": "val_loss",
            "patience": 7,
            "restore_best_weights": True,
            "validation_partition": "patient-grouped inner split",
        },
        "fold_seed_strategy": "seed * 1009 + 1-based outer fold",
        "frozen_epochs": epochs,
        "frozen_learning_rate": learning_rate,
        "batch_size": batch_size,
        "image_harmonization": image_harmonization,
        "source_camera_mapping": IMAGE_SOURCE_CAMERAS,
        "fixed_holdout_random_state": RANDOM_STATE,
        "save_checkpoints": save_checkpoints,
    }
    with open(
        os.path.join(output_dir, "nested_cv_config.json"),
        "w",
        encoding="utf-8",
    ) as config_file:
        json.dump(config, config_file, indent=2)

    return {
        "fold_results": fold_results,
        "summary": summary,
        "paired_tests": paired_tests,
        "config": config,
    }


>>>>>>> TAIMMA
def evaluate_holdout_once(
    model,
    holdout_df,
    preprocess_input,
    batch_size=16,
    use_metadata=False,
    metadata_cols=None,
    class_names=CLASS_NAMES,
    model_name="efficientnet",
<<<<<<< HEAD
=======
    patient_col="ID",
    source_col="data_origin",
    n_bootstrap=2000,
    diagnostics_random_state=42,
    diagnostics_output_dir="artifacts/holdout_diagnostics",
    image_harmonization="fov_clahe",
>>>>>>> TAIMMA
):
    """
    Evaluate the untouched holdout exactly once.

    This function must only be called after architecture/model configuration has
    already been selected using development-data cross-validation.
    """
<<<<<<< HEAD
=======
    required_columns = {patient_col, source_col, "classification_encoded"}
    missing_columns = required_columns - set(holdout_df.columns)
    if missing_columns:
        raise ValueError(
            "Holdout diagnostics require columns that are missing: "
            f"{sorted(missing_columns)}"
        )

>>>>>>> TAIMMA
    input_image_shape = get_input_image_shape(model_name)

    holdout_gen = _build_test_generator(
        holdout_df,
        preprocess_input,
        batch_size,
        target_size=input_image_shape[:2],
        use_metadata=use_metadata,
        metadata_cols=metadata_cols,
<<<<<<< HEAD
=======
        image_harmonization=image_harmonization,
>>>>>>> TAIMMA
    )
    
    holdout_steps = math.ceil(len(holdout_df) / batch_size)

    result = evaluate_model(
        model=model,
        test_ds=holdout_gen,
        y_true=holdout_df["classification_encoded"].values,
        steps=holdout_steps,
        class_names=class_names,
    )

<<<<<<< HEAD
=======
    if len(result["y_true"]) != len(holdout_df):
        raise RuntimeError(
            "Holdout inference did not produce one prediction per record; "
            "diagnostics were not computed."
        )
    diagnostics = evaluate_holdout_diagnostics(
        y_true=result["y_true"],
        y_prob=result["y_pred_probs"],
        source_labels=holdout_df[source_col].to_numpy(),
        patient_ids=holdout_df[patient_col].to_numpy(),
        class_names=class_names,
        n_bootstrap=n_bootstrap,
        random_state=diagnostics_random_state,
    )
    result["advanced_diagnostics"] = diagnostics
    if diagnostics_output_dir is not None:
        export_holdout_diagnostics(diagnostics, diagnostics_output_dir)

    print("\n--- Holdout diagnostics by source ---")
    for scope, scope_result in diagnostics["scopes"].items():
        metrics = scope_result["metrics"]
        print(
            f"{scope}: records={scope_result['records']}, "
            f"patients={scope_result['patients']}, "
            f"macro-F1={metrics['macro_f1']:.4f}, "
            f"balanced-accuracy="
            f"{metrics['balanced_accuracy'] if metrics['balanced_accuracy'] is not None else 'NA'}, "
            f"ECE={metrics['top_label_ece']:.4f}, "
            f"Brier={metrics['multiclass_brier']:.4f}, "
            f"macro-ROC-AUC="
            f"{metrics['macro_roc_auc_ovr'] if metrics['macro_roc_auc_ovr'] is not None else 'NA'}, "
            f"macro-AP="
            f"{metrics['macro_average_precision_ovr'] if metrics['macro_average_precision_ovr'] is not None else 'NA'}"
        )
        print("Confusion matrix:")
        print(scope_result["confusion_matrix"])

    if diagnostics_output_dir is not None:
        print(f"Diagnostic files written to: {diagnostics_output_dir}")
>>>>>>> TAIMMA
    print("\n*** FINAL HOLDOUT EVALUATION COMPLETED ONCE ***")
    return result


def train_final_on_development(
    development_df,
    model_name,
    preprocess_input,
    batch_size=16,
    epochs=30,
    learning_rate=1e-4,
    use_metadata=False,
    metadata_cols=None,
    output_path="artifacts/final_model.keras",
    fine_tune=False,
    fine_tune_layers=30,
    fine_tune_epochs=15,
    fine_tune_learning_rate=1e-5,
    fine_tune_stages=None,
<<<<<<< HEAD
=======
    image_harmonization="fov_clahe",
>>>>>>> TAIMMA
):
    """
    Train the selected final configuration on all 85% development data.

    No holdout labels are used here. The resulting model is then ready for the
    single final holdout evaluation.
    """
    train_df = development_df.copy().reset_index(drop=True)
<<<<<<< HEAD
    input_image_shape = get_input_image_shape(model_name)

=======
    if image_harmonization not in IMAGE_HARMONIZATION_METHODS:
        raise ValueError(
            f"Unknown image_harmonization {image_harmonization!r}; choose from "
            f"{IMAGE_HARMONIZATION_METHODS}."
        )
    input_image_shape = get_input_image_shape(model_name)

    if _is_age_model(model_name):
        use_metadata = True
        metadata_cols = ["age_scaled"]
>>>>>>> TAIMMA
    if use_metadata:
        # For the final model, fit the age scaler on ALL development records.
        train_df, _ = scale_age_feature(
            train_df,
            train_df.copy(),
            age_col="age",
            scaler_save_path=os.path.join(
                os.path.dirname(output_path) or ".",
                "final_model_age_scaler.joblib",
            ),
        )
        metadata_cols = metadata_cols or ["age_scaled"]

    class_weights = calculate_class_weights(train_df, "classification_encoded")

<<<<<<< HEAD
    train_gen, _ = _build_generators(
        train_df,
        train_df,
        preprocess_input,
        batch_size,
        target_size=input_image_shape[:2],
        use_metadata=use_metadata,
        metadata_cols=metadata_cols,
    )
=======
    if _is_age_model(model_name):
        train_gen = create_age_generator(
            train_df,
            batch_size=batch_size,
            age_col="age_scaled",
            shuffle=True,
        )
    else:
        train_gen, _ = _build_generators(
            train_df,
            train_df,
            preprocess_input,
            batch_size,
            target_size=input_image_shape[:2],
            use_metadata=use_metadata,
            metadata_cols=metadata_cols,
            image_harmonization=image_harmonization,
        )
>>>>>>> TAIMMA

    model = build_model(
        model_name=model_name,
        input_image_shape=input_image_shape,
        num_metadata_features=len(metadata_cols or []),
        num_classes=3,
        dropout_rate=0.4,
        use_metadata=use_metadata,
    )

    steps = math.ceil(len(train_df) / batch_size)

    # We use a small validation subset only for early stopping during the final
    # fit. This subset is drawn from development data and never from holdout.
    # The model selection decision has already been made by CV at this point.
    history = train_model(
        model=model,
        train_ds=train_gen,
        val_ds=None,
        epochs=epochs,
        learning_rate=learning_rate,
        steps_per_epoch=steps,
        validation_steps=None,
        save_path=output_path,
        class_weight=class_weights,
    )


<<<<<<< HEAD
    if fine_tune:
=======
    if fine_tune and not _is_age_model(model_name):
>>>>>>> TAIMMA
        # Apply the same progressive fine-tuning schedule selected during CV.
        stages = fine_tune_stages or [fine_tune_layers]
        for stage_number, trainable_layers in enumerate(stages, start=1):
            set_fine_tuning(
                model, model_name, trainable_layers=trainable_layers
            )
            fine_path = (
                os.path.splitext(output_path)[0]
                + f"_finetune_stage_{stage_number}.keras"
            )
            train_model(
                model=model,
                train_ds=train_gen,
                val_ds=None,
                epochs=fine_tune_epochs,
                learning_rate=fine_tune_learning_rate,
                steps_per_epoch=steps,
                validation_steps=None,
                save_path=fine_path,
                class_weight=class_weights,
            )

    return model, history