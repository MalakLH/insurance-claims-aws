"""
Lightweight data preparation script for insurance fraud + CarDD vision datasets.

Runs locally with minimal dependencies (no torch/ultralytics).
Outputs ready-to-use train/val/test splits + YOLO labels without duplicating images.

Usage:
    python scripts/prepare_data.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml
from pycocotools.coco import COCO
from sklearn.model_selection import train_test_split

# Fixed random seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Paths
WORKSPACE_ROOT = Path(__file__).parent.parent
DATASET_ROOT = WORKSPACE_ROOT / "Dataset"
OUTPUT_ROOT = WORKSPACE_ROOT / "data" / "processed"

KAGGLE_CSV = DATASET_ROOT / "archive" / "insurance_data.csv"
CARDD_ROOT = DATASET_ROOT / "CarDD_release" / "CarDD_COCO"

# CarDD damage class mapping (COCO category_id -> YOLO class_id)
# COCO uses 1-indexed, YOLO uses 0-indexed
CARDD_CATEGORIES = {
    1: {"name": "dent", "yolo_class": 0},
    2: {"name": "scratch", "yolo_class": 1},
    3: {"name": "crack", "yolo_class": 2},
    4: {"name": "glass_shatter", "yolo_class": 3},
    5: {"name": "lamp_broken", "yolo_class": 4},
    6: {"name": "tire_flat", "yolo_class": 5},
}

# Columns to drop (PII + post-investigation leakage)
DROP_COLUMNS = [
    "CLAIM_STATUS",  # Converted to fraud_label
    "CUSTOMER_NAME",  # PII
    "SSN",  # PII
    "ROUTING_NUMBER",  # PII
    "ACCT_NUMBER",  # PII
    "ADDRESS_LINE1",  # PII (keep STATE, CITY for regional patterns)
    "ADDRESS_LINE2",  # PII
    "VENDOR_ID",  # Likely assigned post-approval (leakage risk)
    "TRANSACTION_ID",  # Not useful for modeling
]


def load_and_clean_insurance_data() -> pd.DataFrame:
    """Load insurance CSV, filter to Motor claims, create fraud label."""
    print("\n" + "=" * 60)
    print("STEP 1: Load & Clean Insurance Fraud Dataset")
    print("=" * 60)

    df = pd.read_csv(KAGGLE_CSV)
    print(f"+ Loaded {len(df):,} total claims from {KAGGLE_CSV.name}")

    # Filter to Motor insurance only
    motor_df = df[df["INSURANCE_TYPE"] == "Motor"].copy()
    print(f"[OK] Filtered to {len(motor_df):,} Motor claims")

    # Create fraud label: D (Denied) = 1, A (Approved) = 0
    motor_df["fraud_label"] = (motor_df["CLAIM_STATUS"] == "D").astype(int)
    fraud_count = motor_df["fraud_label"].sum()
    fraud_rate = fraud_count / len(motor_df) * 100
    print(f"[OK] Fraud label created: {fraud_count}/{len(motor_df)} ({fraud_rate:.1f}%)")

    # Drop PII and leakage columns
    existing_drops = [col for col in DROP_COLUMNS if col in motor_df.columns]
    motor_df = motor_df.drop(columns=existing_drops)
    print(f"[OK] Dropped {len(existing_drops)} columns: {', '.join(existing_drops[:5])}...")

    # Handle missing values (impute strategically)
    missing_summary = motor_df.isnull().sum()
    missing_cols = missing_summary[missing_summary > 0]
    if len(missing_cols) > 0:
        print(f"[WARN] Missing values detected in {len(missing_cols)} columns - imputing...")
        for col in missing_cols.index[:5]:
            print(f"  - {col}: {missing_cols[col]} missing")
        
        # Impute categorical columns (Pandas 3.0 copy-on-write safe)
        if "CITY" in motor_df.columns:
            motor_df["CITY"] = motor_df["CITY"].fillna("Unknown")
        if "INCIDENT_CITY" in motor_df.columns:
            motor_df["INCIDENT_CITY"] = motor_df["INCIDENT_CITY"].fillna("Unknown")
        if "CUSTOMER_EDUCATION_LEVEL" in motor_df.columns:
            motor_df["CUSTOMER_EDUCATION_LEVEL"] = motor_df["CUSTOMER_EDUCATION_LEVEL"].fillna("Unknown")
        if "AUTHORITY_CONTACTED" in motor_df.columns:
            motor_df["AUTHORITY_CONTACTED"] = motor_df["AUTHORITY_CONTACTED"].fillna("None")
        
        print(f"[OK] Imputed missing values (categorical: 'Unknown'/'None')")

    return motor_df


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified 70/15/15 train/val/test splits on fraud_label."""
    print("\n" + "=" * 60)
    print("STEP 2: Stratified Train/Val/Test Split (70/15/15)")
    print("=" * 60)

    # First split: 70% train, 30% temp
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["fraud_label"],
        random_state=RANDOM_SEED,
    )

    # Second split: split temp into 50/50 (15% val, 15% test of original)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["fraud_label"],
        random_state=RANDOM_SEED,
    )

    # Verify stratification
    print(f"[OK] Train: {len(train_df):,} claims ({len(train_df) / len(df) * 100:.1f}%)")
    print(f"  - Fraud rate: {train_df['fraud_label'].mean() * 100:.2f}%")

    print(f"[OK] Val: {len(val_df):,} claims ({len(val_df) / len(df) * 100:.1f}%)")
    print(f"  - Fraud rate: {val_df['fraud_label'].mean() * 100:.2f}%")

    print(f"[OK] Test: {len(test_df):,} claims ({len(test_df) / len(df) * 100:.1f}%)")
    print(f"  - Fraud rate: {test_df['fraud_label'].mean() * 100:.2f}%")

    return train_df, val_df, test_df


def compute_damage_area_ratios(coco_json_path: Path) -> dict[int, float]:
    """
    Compute ground-truth damage area ratio per image from COCO segmentation masks.

    Returns:
        {image_id: total_damage_area_ratio} where ratio = sum(polygon_areas) / image_area
    """
    coco = COCO(str(coco_json_path))

    image_damage_ratios = {}

    for img_id in coco.imgs.keys():
        img_info = coco.imgs[img_id]
        img_width = img_info["width"]
        img_height = img_info["height"]
        img_area = img_width * img_height

        # Get all annotations for this image
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        # Sum segmentation areas (COCO provides pre-computed area in annotation)
        total_damage_area = sum(ann["area"] for ann in anns)

        # Compute ratio (clamp to [0, 1] in case of annotation errors)
        damage_ratio = min(total_damage_area / img_area, 1.0)
        image_damage_ratios[img_id] = damage_ratio

    return image_damage_ratios


def link_claims_to_images(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Link each Motor claim to 1-3 CarDD images based on INCIDENT_SEVERITY.

    Linking happens WITHIN splits to prevent leakage:
    - train claims -> train2017 images
    - val claims -> val2017 images
    - test claims -> test2017 images

    Severity mapping:
    - Minor Loss: 1 image
    - Major Loss: 2 images
    - Total Loss: 3 images
    """
    print("\n" + "=" * 60)
    print("STEP 3: Link Motor Claims to CarDD Images (Within-Split)")
    print("=" * 60)

    # Load CarDD image lists per split
    cardd_splits = {
        "train": list((CARDD_ROOT / "train2017").glob("*.jpg")),
        "val": list((CARDD_ROOT / "val2017").glob("*.jpg")),
        "test": list((CARDD_ROOT / "test2017").glob("*.jpg")),
    }

    print(f"[OK] CarDD images available:")
    print(f"  - train2017: {len(cardd_splits['train']):,} images")
    print(f"  - val2017: {len(cardd_splits['val']):,} images")
    print(f"  - test2017: {len(cardd_splits['test']):,} images")

    # Compute damage area ratios (ground truth for severity proxy evaluation)
    print("\n[OK] Computing ground-truth damage area ratios from COCO masks...")
    train_ratios = compute_damage_area_ratios(
        CARDD_ROOT / "annotations" / "instances_train2017.json"
    )
    val_ratios = compute_damage_area_ratios(
        CARDD_ROOT / "annotations" / "instances_val2017.json"
    )
    test_ratios = compute_damage_area_ratios(
        CARDD_ROOT / "annotations" / "instances_test2017.json"
    )

    print(f"  - train2017: {len(train_ratios)} images with computed ratios")
    print(f"  - val2017: {len(val_ratios)} images with computed ratios")
    print(f"  - test2017: {len(test_ratios)} images with computed ratios")

    # Severity -> number of images mapping
    severity_map = {
        "Minor Loss": 1,
        "Major Loss": 2,
        "Total Loss": 3,
    }

    def link_split(df: pd.DataFrame, split_name: str, image_paths: list[Path], area_ratios: dict) -> pd.DataFrame:
        """
        Link claims in one split to images from same split.
        
        CRITICAL: Samples images by severity level using damage_area_ratio buckets:
        - Minor Loss: 1 image from bottom third (low damage)
        - Major Loss: 2 images from middle third (moderate damage)
        - Total Loss: 3 images from top third (high damage)
        """
        df = df.copy()

        # Convert image paths to image IDs and sort by damage ratio
        image_ids = [int(p.stem) for p in image_paths]
        
        # Create sorted list of (image_id, damage_ratio) tuples
        image_id_ratio_pairs = [(img_id, area_ratios.get(img_id, 0.0)) for img_id in image_ids]
        image_id_ratio_pairs.sort(key=lambda x: x[1])  # Sort by damage ratio ascending
        
        # Split into thirds based on damage extent
        n_images = len(image_id_ratio_pairs)
        third = n_images // 3
        
        low_damage_images = [img_id for img_id, _ in image_id_ratio_pairs[:third]]
        mid_damage_images = [img_id for img_id, _ in image_id_ratio_pairs[third:2*third]]
        high_damage_images = [img_id for img_id, _ in image_id_ratio_pairs[2*third:]]
        
        # Ensure non-empty buckets
        if not low_damage_images:
            low_damage_images = image_ids[:max(1, n_images // 3)]
        if not mid_damage_images:
            mid_damage_images = image_ids[max(1, n_images // 3):max(2, 2 * n_images // 3)]
        if not high_damage_images:
            high_damage_images = image_ids[max(2, 2 * n_images // 3):]

        linked_images = []
        linked_ratios = []

        for _, row in df.iterrows():
            severity = row.get("INCIDENT_SEVERITY", "Minor Loss")
            
            # Map severity to damage bucket and count
            if severity == "Minor Loss":
                pool = low_damage_images
                n_samples = 1
            elif severity == "Major Loss":
                pool = mid_damage_images
                n_samples = 2
            else:  # Total Loss
                pool = high_damage_images
                n_samples = 3
            
            # Sample from appropriate bucket
            if len(pool) >= n_samples:
                sampled_ids = random.sample(pool, k=n_samples)
            else:
                # Fallback: sample with replacement if bucket too small
                sampled_ids = random.choices(pool, k=n_samples)

            linked_images.append(sampled_ids)

            # Get corresponding area ratios
            sampled_ratios = [area_ratios.get(img_id, 0.0) for img_id in sampled_ids]
            linked_ratios.append(sampled_ratios)

        df["linked_image_ids"] = linked_images
        df["linked_damage_ratios"] = linked_ratios

        # Compute mean damage ratio per claim (for severity proxy evaluation)
        df["mean_damage_ratio"] = df["linked_damage_ratios"].apply(
            lambda ratios: sum(ratios) / len(ratios) if ratios else 0.0
        )

        print(f"  [OK] {split_name}: Linked {len(df)} claims to images")
        print(f"    - Damage buckets: low={len(low_damage_images)}, mid={len(mid_damage_images)}, high={len(high_damage_images)}")
        severity_counts = df["INCIDENT_SEVERITY"].value_counts()
        for sev, count in severity_counts.items():
            avg_ratio = df[df["INCIDENT_SEVERITY"] == sev]["mean_damage_ratio"].mean()
            print(f"    - {sev}: {count} claims (avg damage ratio: {avg_ratio:.3f})")

        return df

    train_df = link_split(train_df, "train", cardd_splits["train"], train_ratios)
    val_df = link_split(val_df, "val", cardd_splits["val"], val_ratios)
    test_df = link_split(test_df, "test", cardd_splits["test"], test_ratios)

    return train_df, val_df, test_df


def save_processed_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Save processed dataframes to parquet and CSV."""
    print("\n" + "=" * 60)
    print("STEP 4: Save Processed Data")
    print("=" * 60)

    # Create output directories
    (OUTPUT_ROOT / "splits").mkdir(parents=True, exist_ok=True)

    # Combine all splits for full parquet
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_df["split"] = (
        ["train"] * len(train_df) + ["val"] * len(val_df) + ["test"] * len(test_df)
    )

    parquet_path = OUTPUT_ROOT / "linked_claims.parquet"
    full_df.to_parquet(parquet_path, index=False)
    print(f"[OK] Saved {parquet_path.relative_to(WORKSPACE_ROOT)}")
    print(f"  - {len(full_df):,} total claims with linked images")

    # Save individual split CSVs
    for split_df, split_name in [(train_df, "train"), (val_df, "val"), (test_df, "test")]:
        csv_path = OUTPUT_ROOT / "splits" / f"{split_name}.csv"
        split_df.to_csv(csv_path, index=False)
        print(f"[OK] Saved {csv_path.relative_to(WORKSPACE_ROOT)}")


def convert_coco_to_yolo(split_name: str, coco_json_path: Path) -> None:
    """
    Convert COCO annotations to YOLO .txt label files.

    YOLO format per line: <class_id> <x_center> <y_center> <width> <height>
    All coordinates normalized to [0, 1].
    """
    coco = COCO(str(coco_json_path))

    output_label_dir = OUTPUT_ROOT / "yolo" / "labels" / split_name
    output_label_dir.mkdir(parents=True, exist_ok=True)

    converted_count = 0

    for img_id in coco.imgs.keys():
        img_info = coco.imgs[img_id]
        img_width = img_info["width"]
        img_height = img_info["height"]
        img_filename = img_info["file_name"]  # e.g., "000001.jpg"
        img_id_str = Path(img_filename).stem  # e.g., "000001"

        # Get all annotations for this image
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        if not anns:
            # Create empty label file for images with no annotations
            label_path = output_label_dir / f"{img_id_str}.txt"
            label_path.write_text("")
            continue

        # Convert each annotation to YOLO format
        yolo_lines = []
        for ann in anns:
            category_id = ann["category_id"]
            yolo_class = CARDD_CATEGORIES[category_id]["yolo_class"]

            # COCO bbox: [x_min, y_min, width, height] in absolute pixels
            x_min, y_min, bbox_w, bbox_h = ann["bbox"]

            # Convert to YOLO normalized format: [x_center, y_center, width, height]
            x_center = (x_min + bbox_w / 2) / img_width
            y_center = (y_min + bbox_h / 2) / img_height
            norm_w = bbox_w / img_width
            norm_h = bbox_h / img_height

            # Clamp to [0, 1] in case of annotation errors
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            norm_w = max(0.0, min(1.0, norm_w))
            norm_h = max(0.0, min(1.0, norm_h))

            yolo_lines.append(f"{yolo_class} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

        # Write YOLO label file
        label_path = output_label_dir / f"{img_id_str}.txt"
        label_path.write_text("\n".join(yolo_lines) + "\n")
        converted_count += 1

    print(f"  [OK] {split_name}: Converted {converted_count} label files")


def create_yolo_dataset() -> None:
    """
    Convert COCO annotations to YOLO format and create data.yaml.
    
    Creates symlinks on Linux/Colab (0 MB disk), skips on Windows (graceful fallback).
    YOLO requires images/ and labels/ to match paths for automatic label discovery.
    """
    print("\n" + "=" * 60)
    print("STEP 5: Convert COCO -> YOLO Format (Labels + Image Symlinks)")
    print("=" * 60)

    # Convert each split
    convert_coco_to_yolo("train", CARDD_ROOT / "annotations" / "instances_train2017.json")
    convert_coco_to_yolo("val", CARDD_ROOT / "annotations" / "instances_val2017.json")
    convert_coco_to_yolo("test", CARDD_ROOT / "annotations" / "instances_test2017.json")

    # Create image symlinks (required for YOLO to find labels via /images/ -> /labels/ path swap)
    print("\n[OK] Creating image symlinks for YOLO path resolution...")
    
    import sys
    import os
    
    yolo_images_root = OUTPUT_ROOT / "yolo" / "images"
    can_create_symlinks = True
    
    # Check if we can create symlinks (may fail on Windows without admin rights)
    if sys.platform == "win32":
        print("  [WARN] Windows detected - symlink creation may require admin rights")
        try:
            # Test symlink creation
            test_link = OUTPUT_ROOT / "yolo" / ".test_symlink"
            test_target = CARDD_ROOT / "train2017"
            test_link.symlink_to(test_target, target_is_directory=True)
            test_link.unlink()
            print("  [OK] Symlink test passed")
        except (OSError, NotImplementedError) as e:
            print(f"  [WARN] Symlinks not available: {e}")
            print("  -> Will use absolute paths in data.yaml (works for notebook training)")
            can_create_symlinks = False
    
    if can_create_symlinks:
        for split_name, source_dir_name in [("train", "train2017"), ("val", "val2017"), ("test", "test2017")]:
            split_images_dir = yolo_images_root / split_name
            split_images_dir.mkdir(parents=True, exist_ok=True)
            
            source_images = list((CARDD_ROOT / source_dir_name).glob("*.jpg"))
            created_links = 0
            
            for src_img in source_images:
                dst_link = split_images_dir / src_img.name
                
                # Skip if symlink already exists
                if dst_link.exists() or dst_link.is_symlink():
                    continue
                
                try:
                    # Create relative symlink (more portable)
                    rel_path = os.path.relpath(src_img, dst_link.parent)
                    dst_link.symlink_to(rel_path)
                    created_links += 1
                except (OSError, NotImplementedError):
                    # Fallback: skip symlinks on Windows
                    can_create_symlinks = False
                    break
            
            if created_links > 0:
                print(f"  [OK] {split_name}: Created {created_links} symlinks (0 MB disk usage)")
    
    # Create YOLO data.yaml config
    if can_create_symlinks:
        # Use relative paths from yolo/ root (images/ and labels/ siblings)
        data_yaml = {
            "path": str((OUTPUT_ROOT / "yolo").absolute()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": 6,
            "names": ["dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"],
        }
        print(f"\n[OK] Using symlinked images/ structure (YOLO will auto-discover labels/)")
    else:
        # Fallback: use absolute paths to original images + explicit labels path
        data_yaml = {
            "path": str(CARDD_ROOT.absolute()),
            "train": "train2017",
            "val": "val2017",
            "test": "test2017",
            "nc": 6,
            "names": ["dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"],
        }
        print(f"\n[WARN] Using absolute paths (Windows fallback - notebook will recreate symlinks)")

    yaml_path = OUTPUT_ROOT / "yolo" / "data.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)

    print(f"\n[OK] Saved {yaml_path.relative_to(WORKSPACE_ROOT)}")
    if can_create_symlinks:
        print(f"  - Images: {yolo_images_root.relative_to(WORKSPACE_ROOT)} (symlinks)")
    else:
        print(f"  - Images: {CARDD_ROOT} (original paths)")
    print(f"  - Labels: {(OUTPUT_ROOT / 'yolo' / 'labels').relative_to(WORKSPACE_ROOT)}")


def print_summary() -> None:
    """Print final summary of outputs."""
    print("\n" + "=" * 60)
    print("DATA PREPARATION COMPLETE [OK]")
    print("=" * 60)

    print("\nOutputs created:")
    print(f"  1. {OUTPUT_ROOT.relative_to(WORKSPACE_ROOT) / 'linked_claims.parquet'}")
    print(f"     - Motor claims with fraud labels + linked CarDD image IDs")

    print(f"\n  2. {OUTPUT_ROOT.relative_to(WORKSPACE_ROOT) / 'splits' / '*.csv'}")
    print(f"     - train.csv, val.csv, test.csv (stratified on fraud_label)")

    print(f"\n  3. {OUTPUT_ROOT.relative_to(WORKSPACE_ROOT) / 'yolo' / 'labels' / '*' / '*.txt'}")
    print(f"     - YOLO-format annotation files (images NOT duplicated)")

    print(f"\n  4. {OUTPUT_ROOT.relative_to(WORKSPACE_ROOT) / 'yolo' / 'data.yaml'}")
    print(f"     - YOLO dataset config (points to original image locations)")

    print("\nNext steps:")
    print("  - Upload to Google Drive / Kaggle for Colab/Kaggle notebook training")
    print("  - Run notebooks/01_data_prep_and_yolo_train.ipynb for YOLO training")

    print("\n" + "=" * 60)


def main() -> None:
    """Main data preparation pipeline."""
    print("\n" + "=" * 60)
    print("INSURANCE FRAUD + CARDD DATA PREPARATION")
    print("=" * 60)
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Workspace: {WORKSPACE_ROOT}")
    print(f"Dataset root: {DATASET_ROOT}")
    print(f"Output root: {OUTPUT_ROOT}")

    # Step 1: Load and clean insurance data
    motor_df = load_and_clean_insurance_data()

    # Step 2: Stratified split
    train_df, val_df, test_df = stratified_split(motor_df)

    # Step 3: Link claims to CarDD images (within-split, no leakage)
    train_df, val_df, test_df = link_claims_to_images(train_df, val_df, test_df)

    # Step 4: Save processed data
    save_processed_data(train_df, val_df, test_df)

    # Step 5: Convert COCO to YOLO format
    create_yolo_dataset()

    # Print summary
    print_summary()


if __name__ == "__main__":
    main()
