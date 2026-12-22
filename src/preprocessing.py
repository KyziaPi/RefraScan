# src/preprocessing.py
import os
import random
import cv2
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight


CLASS_NAMES = ["Emmetropia", "Myopia", "Hyperopia"]
CLASS_MAPPING = {"Emmetropia": 0, "Myopia": 1, "Hyperopia": 2}

# Refractive measurements are intentionally excluded from every model input.
TARGET_DERIVED_COLUMNS = {
    "sphere",
    "cylinder",
    "spherical_equivalent",
    "spherical equivalent",
    "spherical_equivalent_d",
    "se",
}


def load_and_clean_data(csv_path, img_dir):
    """Load the RefraScan CSV and construct the expected fundus-image paths."""
    df = pd.read_csv(csv_path)

    required_cols = {"ID", "eye_side", "classification"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required dataset columns: {sorted(missing)}")

    def create_filename(row):
        side = "OD" if str(row["eye_side"]).lower() == "right" else "OS"
        return f"RET{str(row['ID']).zfill(3)}{side}.jpg"

    df["full_path"] = df.apply(
        lambda r: os.path.join(img_dir, create_filename(r)), axis=1
    )

    return df


def validate_dataset(df, patient_col="ID", target_col="classification"):
    """
    Validate the RefraScan dataset before model development.

    Important:
    - A patient may legitimately have different refractive-error
      classifications between the two eyes.
    - Therefore, mixed classifications within a patient are reported
      but are NOT treated as an error.
    - Patient ID is still used as the grouping variable during splitting
      so that both eyes of a patient always remain in the same split.
    """

    print("\n" + "=" * 70)
    print("DATASET VALIDATION")
    print("=" * 70)

    # ---------------------------------------------------------------
    # 1. Check required columns
    # ---------------------------------------------------------------
    required_columns = [patient_col, target_col]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print(f"\nTotal records       : {len(df):,}")
    print(f"Unique patients     : {df[patient_col].nunique():,}")

    # ---------------------------------------------------------------
    # 2. Check missing patient IDs
    # ---------------------------------------------------------------
    missing_patients = df[patient_col].isna().sum()

    print(f"Missing patient IDs : {missing_patients:,}")

    if missing_patients > 0:
        raise ValueError(
            "Some records do not have a patient ID. "
            "Patient-level leakage prevention cannot be guaranteed."
        )

    # ---------------------------------------------------------------
    # 3. Check missing target labels
    # ---------------------------------------------------------------
    missing_labels = df[target_col].isna().sum()

    print(f"Missing labels      : {missing_labels:,}")

    if missing_labels > 0:
        raise ValueError(
            "Some records have missing target labels."
        )

    # ---------------------------------------------------------------
    # 4. Check duplicate rows
    # ---------------------------------------------------------------
    duplicate_rows = df.duplicated().sum()

    print(f"Duplicate rows      : {duplicate_rows:,}")

    if duplicate_rows > 0:
        print(
            "WARNING: Duplicate rows were detected. "
            "Review them before training."
        )

    # ---------------------------------------------------------------
    # 5. Check class distribution
    # ---------------------------------------------------------------
    print("\nClass distribution:")
    print(df[target_col].value_counts(dropna=False))

    # ---------------------------------------------------------------
    # 6. Check whether patients have multiple eye-level classes
    # ---------------------------------------------------------------
    #
    # This is NOT an error.
    #
    # Example:
    #
    # Patient 001
    #   Right eye -> Myopia
    #   Left eye  -> Emmetropia
    #
    # This is clinically possible. The important requirement is that
    # both records remain in the SAME train/validation/test split.
    # ---------------------------------------------------------------

    patient_class_counts = (
        df.groupby(patient_col)[target_col]
        .nunique()
    )

    mixed_patients = patient_class_counts[
        patient_class_counts > 1
    ]

    print(
        f"\nPatients with multiple target classes: "
        f"{len(mixed_patients):,}"
    )

    if len(mixed_patients) > 0:
        print(
            "These patients have different classifications between "
            "their eyes. This is allowed."
        )

        print("\nExample mixed-class patients:")

        example_ids = mixed_patients.head(10).index

        print(
            df[
                df[patient_col].isin(example_ids)
            ][
                [patient_col, target_col]
            ].sort_values(patient_col).to_string(index=False)
        )

    # ---------------------------------------------------------------
    # 7. Check for invalid target classes
    # ---------------------------------------------------------------
    valid_classes = {
        "Emmetropia",
        "Myopia",
        "Hyperopia"
    }

    observed_classes = set(
        df[target_col]
        .dropna()
        .astype(str)
        .str.strip()
    )

    invalid_classes = observed_classes - valid_classes

    if invalid_classes:
        raise ValueError(
            f"Unexpected target classes detected: {invalid_classes}. "
            f"Expected only: {valid_classes}"
        )

    print("\nValid target classes confirmed:")
    print(sorted(observed_classes))

    # ---------------------------------------------------------------
    # 8. Check image paths
    # ---------------------------------------------------------------
    if "image_path" in df.columns:

        missing_images = (
            ~df["image_path"]
            .apply(os.path.exists)
        ).sum()

        print(f"\nMissing image files : {missing_images:,}")

        if missing_images > 0:
            raise ValueError(
                f"{missing_images} image files could not be found."
            )

    # ---------------------------------------------------------------
    # 9. Check target-derived refractive measurement columns
    # ---------------------------------------------------------------
    #
    # Sphere, cylinder, spherical equivalent, etc. must NOT be used
    # as model inputs because they directly determine the target class.
    #
    # We only report their presence here. They are not passed into
    # the model.
    # ---------------------------------------------------------------

    target_derived_keywords = [
        "sphere",
        "cylinder",
        "cyl",
        "spherical_equivalent",
        "spherical equivalent",
        "refractive",
        "refraction",
        "diopter",
        "power"
    ]

    target_derived_columns = []

    for column in df.columns:

        column_lower = str(column).lower()

        if any(
            keyword in column_lower
            for keyword in target_derived_keywords
        ):
            target_derived_columns.append(column)

    if target_derived_columns:

        print(
            "\nTarget-derived refractive measurement columns detected:"
        )

        for column in target_derived_columns:
            print(f"  - {column}")

        print(
            "\nThese columns will NOT be used as model inputs."
        )

    # ---------------------------------------------------------------
    # 10. Final validation summary
    # ---------------------------------------------------------------

    print("\n" + "-" * 70)
    print("DATASET VALIDATION COMPLETE")
    print("-" * 70)

    print(
        "Patient-level grouping will be enforced during all "
        "development/holdout splits."
    )

    print(
        "Mixed eye-level classifications within a patient are allowed."
    )

    return df


def encode_target(df, source_col="classification", target_col="classification_encoded"):
    """Encode the three clinical classes using the fixed class mapping."""
    df = df.copy()
    df[target_col] = df[source_col].map(CLASS_MAPPING)
    if df[target_col].isna().any():
        raise ValueError("Target encoding produced missing values.")
    df[target_col] = df[target_col].astype(int)
    return df


def majority_class_baseline(df, target_col="classification_encoded"):
    """Return the majority-class baseline for reference."""
    counts = df[target_col].value_counts().sort_index()
    majority_class = int(counts.idxmax())
    accuracy = float(counts.max() / counts.sum())
    return {
        "majority_class": majority_class,
        "majority_class_name": CLASS_NAMES[majority_class],
        "accuracy": accuracy,
        "class_counts": counts.to_dict(),
    }


def load_and_preprocess_image(img_path, target_size):
    """Load an RGB fundus image and resize it with preserved aspect ratio."""
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at path: {img_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    th, tw = target_size
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.zeros((th, tw, 3), dtype=np.uint8)
    top = (th - nh) // 2
    left = (tw - nw) // 2
    padded[top : top + nh, left : left + nw] = resized
    return padded


def augment_image(img):
    """Apply the same mild augmentation policy to every architecture."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]

    # Keep augmentation independent of the target label. This prevents the
    # augmentation policy itself from becoming a class-specific signal.
    if random.random() < 0.50:
        angle = random.uniform(-10.0, 10.0)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    if random.random() < 0.50:
        img = cv2.flip(img, 1)

    if random.random() < 0.30:
        brightness = random.uniform(-0.08, 0.08) * 255.0
        contrast = random.uniform(0.90, 1.10)
        img = (img - 127.5) * contrast + 127.5 + brightness

    if random.random() < 0.25:
        crop_factor = random.uniform(0.94, 0.98)
        new_h, new_w = int(h * crop_factor), int(w * crop_factor)
        top = random.randint(0, h - new_h)
        left = random.randint(0, w - new_w)
        img = cv2.resize(
            img[top : top + new_h, left : left + new_w],
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

    return np.clip(img, 0.0, 255.0).astype(np.float32)


def create_image_generator(
    df,
    batch_size=16,
    target_size=(300, 300),
    augment=False,
    preprocess_fn=None,
    shuffle=False,
):
    """
    Create a finite deterministic generator for validation/test and a shuffled
    generator for training.

    Unlike the original implementation, validation/test records are not sampled
    randomly with replacement. Every evaluation sample is seen exactly once.
    """
    
    df_copy = df.copy().reset_index(drop=True)
    indices = np.arange(len(df_copy))

    while True:
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]

            images = []
            labels = []

            for idx in batch_indices:
                row = df_copy.iloc[idx]
                img = load_and_preprocess_image(row["full_path"], target_size)

                if augment:
                    img = augment_image(img)
                if preprocess_fn is not None:
                    img = preprocess_fn(img)

                images.append(img)
                labels.append(int(row["classification_encoded"]))

            yield np.asarray(images, dtype=np.float32),np.asarray(labels, dtype=np.int32)


def create_multimodal_generator(
    df,
    metadata_cols,
    batch_size=16,
    target_size=(300, 300),
    augment=False,
    preprocess_fn=None,
    shuffle=False,
    origin_categories=None,
):
    """Multimodal generator supporting numeric features and optional data_origin."""
    if not metadata_cols:
        raise ValueError("metadata_cols must contain at least one feature.")

    df_copy = df.copy().reset_index(drop=True)

    # Separate numeric columns from categorical columns (like 'data_origin')
    numeric_cols = [c for c in metadata_cols if pd.api.types.is_numeric_dtype(df_copy[c])]
    cat_cols = [c for c in metadata_cols if c not in numeric_cols]

    meta_parts = []

    if numeric_cols:
        meta_parts.append(df_copy[numeric_cols].astype(np.float32).values)

    if cat_cols:
        for col in cat_cols:
            if col == "data_origin" and origin_categories is not None:
                # Enforce consistent column order across train/val/test
                cat_series = pd.Categorical(df_copy[col], categories=origin_categories)
                dummies = pd.get_dummies(cat_series, prefix=col, dtype=np.float32)
            else:
                dummies = pd.get_dummies(df_copy[col], prefix=col, dtype=np.float32)
            meta_parts.append(dummies.values)

    metadata = np.hstack(meta_parts).astype(np.float32)
    indices = np.arange(len(df_copy))

    while True:
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            images = []
            meta_batch = []
            labels = []

            for idx in batch_indices:
                row = df_copy.iloc[idx]
                img = load_and_preprocess_image(row["full_path"], target_size)
                if augment:
                    img = augment_image(img)
                if preprocess_fn is not None:
                    img = preprocess_fn(img)
                images.append(img)
                meta_batch.append(metadata[idx])
                labels.append(int(row["classification_encoded"]))

            yield (
                np.asarray(images, dtype=np.float32),
                np.asarray(meta_batch, dtype=np.float32),
            ), np.asarray(labels, dtype=np.int32)
            

def split_data_by_patient(df, patient_col='ID', target_col='classification_encoded', test_size=0.30, val_ratio=0.50, random_state=42):
    """
    Splits a DataFrame by patient ID using stratified sampling to prevent data leakage 
    across bilateral eye samples while maintaining class balance.

    Parameters:
      df (pd.DataFrame): The input DataFrame.
      patient_col (str): Column name containing patient IDs.
      target_col (str): Column name containing target classification labels.
      test_size (float): Fraction of patients for temp split (Val + Test). Default 0.30 (70% Train).
      val_ratio (float): Fraction of temp split assigned to Val vs Test. Default 0.50 (15% Val, 15% Test).
      random_state (int): Seed for reproducibility.

    Returns:
      train_df, val_df, test_df (tuple of pd.DataFrame): DataFrames for train, val, and test splits.
    """
    df = df.copy()

    # Get primary classification label per unique patient ID for stratification
    patient_classes = df.groupby(patient_col)[target_col].first()
    unique_ids = patient_classes.index.values
    unique_labels = patient_classes.values

    # 1. First split: Train vs Temp (Val + Test)
    train_ids, temp_ids, _, temp_labels = train_test_split(
        unique_ids,
        unique_labels,
        test_size=test_size,
        stratify=unique_labels,
        random_state=random_state
    )

    # 2. Second split: Temp into Val and Test
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=val_ratio,
        stratify=temp_labels,
        random_state=random_state
    )

    # 3. Filter full dataset by patient IDs to preserve all eye images without leakage
    train_df = df[df[patient_col].isin(train_ids)].copy().reset_index(drop=True)
    val_df = df[df[patient_col].isin(val_ids)].copy().reset_index(drop=True)
    test_df = df[df[patient_col].isin(test_ids)].copy().reset_index(drop=True)

    return train_df, val_df, test_df


def create_age_generator(
    df,
    batch_size=16,
    age_col="age_scaled",
    shuffle=False,
):
    """Create a finite generator for an age-only three-class model."""
    df_copy = df.copy().reset_index(drop=True)
    indices = np.arange(len(df_copy))

    if age_col not in df_copy.columns:
        raise ValueError(
            f"Age column {age_col!r} is missing. Scale the age feature before "
            "creating an age-only generator."
        )

    while True:
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            ages = df_copy.iloc[batch_indices][age_col].astype(
                np.float32
            ).to_numpy().reshape(-1, 1)
            labels = df_copy.iloc[batch_indices][
                "classification_encoded"
            ].astype(np.int32).to_numpy()

            yield ages, labels


def calculate_class_weights(df, target_col):
    """Calculate weights from the training fold only."""
    classes = np.unique(df[target_col])
    weights = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=df[target_col].values,
    )
    return dict(zip(classes, weights))


def scale_age_feature(
    train_df,
    val_df,
    test_df=None,
    age_col="age",
    scaler_save_path=None,
):
    """Fit age scaling on training data only and apply it to other splits."""
    scaler = MinMaxScaler()
    train_df = train_df.copy()
    val_df = val_df.copy()

    train_df[f"{age_col}_scaled"] = scaler.fit_transform(train_df[[age_col]])
    val_df[f"{age_col}_scaled"] = scaler.transform(val_df[[age_col]])

    if test_df is not None:
        test_df = test_df.copy()
        test_df[f"{age_col}_scaled"] = scaler.transform(test_df[[age_col]])

    if scaler_save_path:
        joblib.dump(scaler, scaler_save_path)

    if test_df is not None:
        return train_df, val_df, test_df
    return train_df, val_df
