
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# --------------------------------------------------
# Paths
# --------------------------------------------------

DATA_ROOT = Path(r"D:\bakia\datasets\HAM10000")
IMAGE_ROOT = DATA_ROOT / "extracted"
METADATA_PATH = DATA_ROOT / "HAM10000_metadata"

OUTPUT_ROOT = DATA_ROOT / "splits"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# --------------------------------------------------
# Load metadata
# --------------------------------------------------

df = pd.read_csv(METADATA_PATH)

required_columns = {"image_id", "lesion_id", "dx"}
missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing metadata columns: {missing_columns}")

# --------------------------------------------------
# Validate image files
# --------------------------------------------------

df["image_path"] = df["image_id"].apply(
    lambda image_id: str(IMAGE_ROOT / f"{image_id}.jpg")
)

missing_images = df[
    ~df["image_path"].apply(lambda path: Path(path).is_file())
]

if not missing_images.empty:
    raise FileNotFoundError(
        f"{len(missing_images)} metadata records have missing images."
    )

if df["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs found.")

# --------------------------------------------------
# Group-aware stratified splitting
#
# First: 15% test
# Remaining: 85%
# Then: 15/85 of the remaining data for validation
# --------------------------------------------------

X = df["image_id"]
y = df["dx"]
groups = df["lesion_id"]

outer_splitter = StratifiedGroupKFold(
    n_splits=20,
    shuffle=True,
    random_state=RANDOM_STATE,
)

train_val_indices, test_indices = next(
    outer_splitter.split(X, y, groups)
)

train_val_df = df.iloc[train_val_indices].copy()
test_df = df.iloc[test_indices].copy()

inner_splitter = StratifiedGroupKFold(
    n_splits=17,
    shuffle=True,
    random_state=RANDOM_STATE + 1,
)

train_indices, val_indices = next(
    inner_splitter.split(
        train_val_df["image_id"],
        train_val_df["dx"],
        train_val_df["lesion_id"],
    )
)

train_df = train_val_df.iloc[train_indices].copy()
val_df = train_val_df.iloc[val_indices].copy()

# --------------------------------------------------
# Verify lesion-level isolation
# --------------------------------------------------

train_lesions = set(train_df["lesion_id"])
val_lesions = set(val_df["lesion_id"])
test_lesions = set(test_df["lesion_id"])

assert train_lesions.isdisjoint(val_lesions)
assert train_lesions.isdisjoint(test_lesions)
assert val_lesions.isdisjoint(test_lesions)

# Verify every record appears exactly once
all_ids = (
    set(train_df["image_id"])
    | set(val_df["image_id"])
    | set(test_df["image_id"])
)

assert len(all_ids) == len(df)
assert len(train_df) + len(val_df) + len(test_df) == len(df)

# --------------------------------------------------
# Save manifests
# --------------------------------------------------

train_df.to_csv(OUTPUT_ROOT / "train.csv", index=False)
val_df.to_csv(OUTPUT_ROOT / "val.csv", index=False)
test_df.to_csv(OUTPUT_ROOT / "test.csv", index=False)

# --------------------------------------------------
# Report
# --------------------------------------------------

print("\n========== HAM10000 SPLIT SUMMARY ==========")

for name, split_df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df),
]:
    print(f"\n{name}")
    print(f"Images: {len(split_df)}")
    print(f"Unique lesions: {split_df['lesion_id'].nunique()}")
    print("\nClass distribution:")
    print(split_df["dx"].value_counts().sort_index())

print("\n========== VERIFICATION ==========")
print("Total images:", len(all_ids))
print("Total lesions:", df["lesion_id"].nunique())
print("Lesion overlap: NONE")
print("Image duplication: NONE")
print("All image files found: YES")

print("\nSplit files saved to:", OUTPUT_ROOT)
