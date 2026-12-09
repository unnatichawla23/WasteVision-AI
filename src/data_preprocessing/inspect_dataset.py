from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import hashlib

# --------------------------------------------------
# 1. Dataset Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/raw/dataset-resized")

CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]


# --------------------------------------------------
# 2. Inspect Dataset
# --------------------------------------------------

def inspect_dataset():

    print("\n========== DATASET INSPECTION ==========\n")

    image_files = []

    for category in CATEGORIES:
        category_path = DATASET_PATH / category

        images = list(category_path.glob("*.jpg"))
        image_files.extend(images)

        print(f"{category.capitalize():12}: {len(images)} images")

    print("\nTotal images:", len(image_files))


    # --------------------------------------------------
    # 3. Check Image Properties
    # --------------------------------------------------

    formats = Counter()
    dimensions = Counter()
    color_modes = Counter()

    for image_path in image_files:

        with Image.open(image_path) as img:
            formats[image_path.suffix.lower()] += 1
            dimensions[img.size] += 1
            color_modes[img.mode] += 1

    print("\n========== IMAGE PROPERTIES ==========")

    print("Formats:", formats)
    print("Dimensions:", dimensions)
    print("Color modes:", color_modes)


    # --------------------------------------------------
    # 4. Detect Exact Duplicate Images
    # --------------------------------------------------

    hash_groups = defaultdict(list)

    for image_path in image_files:

        image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()

        hash_groups[image_hash].append(image_path)

    duplicates = {
        image_hash: paths
        for image_hash, paths in hash_groups.items()
        if len(paths) > 1
    }

    print("\n========== DUPLICATE DETECTION ==========")

    print("Unique images:", len(hash_groups))
    print("Duplicate groups:", len(duplicates))

    for paths in duplicates.values():

        print("\nDuplicate pair:")

        for path in paths:
            print(" ", path)


    # --------------------------------------------------
    # 5. Final Summary
    # --------------------------------------------------

    extra_duplicates = sum(
        len(paths) - 1
        for paths in duplicates.values()
    )

    print("\n========== FINAL SUMMARY ==========")

    print("Total images:", len(image_files))
    print("Unique images:", len(hash_groups))
    print("Extra duplicate images:", extra_duplicates)

    print("\nDataset inspection completed successfully!")


# --------------------------------------------------
# 6. Main Execution
# --------------------------------------------------

if __name__ == "__main__":
    inspect_dataset()
