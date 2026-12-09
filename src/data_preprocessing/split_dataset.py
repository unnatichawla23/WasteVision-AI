from pathlib import Path
import hashlib
import pandas as pd

from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/raw/dataset-resized")
OUTPUT_PATH = Path("data/processed")

CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

RANDOM_SEED = 42


# --------------------------------------------------
# 2. Detect and Exclude Duplicate Images
# --------------------------------------------------

def remove_duplicates(image_files):

    hash_groups = {}

    for image_path in image_files:

        image_hash = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        hash_groups.setdefault(image_hash, []).append(image_path)

    # Exclude every file belonging to a duplicate group.
    duplicate_files = {
        path
        for paths in hash_groups.values()
        if len(paths) > 1
        for path in paths
    }

    unique_files = [
        path for path in image_files
        if path not in duplicate_files
    ]

    print("Duplicate groups:", sum(
        1 for paths in hash_groups.values() if len(paths) > 1
    ))

    print("Excluded duplicate files:", len(duplicate_files))
    print("Remaining unique images:", len(unique_files))

    return unique_files


# --------------------------------------------------
# 3. Prepare Dataset Records
# --------------------------------------------------

def prepare_dataset():

    records = []

    for category in CATEGORIES:

        category_path = DATASET_PATH / category

        for image_path in category_path.glob("*.jpg"):

            records.append({
                "image_path": image_path.as_posix(),
                "label": category
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# 4. Stratified Train / Validation / Test Split
# --------------------------------------------------

def split_dataset():

    print("\n========== DATASET SPLITTING ==========\n")

    df = prepare_dataset()

    print("Original dataset size:", len(df))

    # Remove exact duplicates.
    image_paths = [
        Path(path)
        for path in df["image_path"]
    ]

    unique_files = remove_duplicates(image_paths)

    unique_paths = {
        path.as_posix() for path in unique_files
    }

    df = df[
        df["image_path"].isin(unique_paths)
    ].copy()

    # First split: 70% training, 30% temporary.
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=df["label"]
    )

    # Second split: 15% validation, 15% testing.
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["label"]
    )

    # Save CSV manifests.
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(OUTPUT_PATH / "train.csv", index=False)
    val_df.to_csv(OUTPUT_PATH / "validation.csv", index=False)
    test_df.to_csv(OUTPUT_PATH / "test.csv", index=False)

    # --------------------------------------------------
    # 5. Display Split Summary
    # --------------------------------------------------

    print("\n========== SPLIT SUMMARY ==========\n")

    print("Training images:", len(train_df))
    print("Validation images:", len(val_df))
    print("Testing images:", len(test_df))
    print("Total images:", len(train_df) + len(val_df) + len(test_df))

    print("\n========== CLASS DISTRIBUTION ==========")

    distribution = pd.DataFrame({
        "Training": train_df["label"].value_counts(),
        "Validation": val_df["label"].value_counts(),
        "Testing": test_df["label"].value_counts()
    }).fillna(0).astype(int)

    print(distribution.sort_index())

    print("\nDataset splitting completed successfully!")


# --------------------------------------------------
# 6. Main Execution
# --------------------------------------------------

if __name__ == "__main__":
    split_dataset()