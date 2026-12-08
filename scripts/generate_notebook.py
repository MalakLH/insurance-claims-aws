"""Generate the fixed 01_data_prep_and_yolo_train.ipynb with all corrections."""

import json
from pathlib import Path

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Insurance Claims: Data Prep + YOLOv11n Training\n\n",
                "**Purpose:** All-in-one notebook for Google Colab / Kaggle GPU environments\n\n",
                "**Pipeline:**\n",
                "1. Mount Drive / Load Kaggle Dataset\n",
                "2. Install dependencies\n",
                "3. Run data prep (Motor claims + CarDD linking + COCO→YOLO)\n",
                "4. Train YOLOv11n (25 epochs, 640px, batch 16)\n",
                "5. Evaluate mAP50 + per-class metrics + severity proxy MAE\n",
                "6. Export best.pt + metrics JSON"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Environment setup\n",
                "import sys, os\n",
                "from pathlib import Path\n\n",
                "IN_COLAB = 'google.colab' in sys.modules\n",
                "IN_KAGGLE = 'KAGGLE_URL_BASE' in os.environ\n\n",
                "WORKSPACE_ROOT = Path('/content') if IN_COLAB else Path('/kaggle/working') if IN_KAGGLE else Path.cwd().parent\n",
                "print(f\"Environment: {'Colab' if IN_COLAB else 'Kaggle' if IN_KAGGLE else 'Local'}\")\n",
                "print(f\"Workspace: {WORKSPACE_ROOT}\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Install dependencies\n",
                "!pip install -q ultralytics pycocotools pandas pyarrow scikit-learn pyyaml matplotlib seaborn"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Imports\n",
                "import json, random\n",
                "import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns, yaml\n",
                "from pycocotools.coco import COCO\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.metrics import mean_absolute_error\n",
                "from ultralytics import YOLO\n\n",
                "RANDOM_SEED = 42\n",
                "random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)\n",
                "print('✓ Imports successful')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Define paths\n",
                "DATASET_ROOT = WORKSPACE_ROOT / 'Dataset'\n",
                "OUTPUT_ROOT = WORKSPACE_ROOT / 'data' / 'processed'\n",
                "KAGGLE_CSV = DATASET_ROOT / 'archive' / 'insurance_data.csv'\n",
                "CARDD_ROOT = DATASET_ROOT / 'CarDD_release' / 'CarDD_COCO'\n\n",
                "CARDD_CATEGORIES = {1: {'name': 'dent', 'yolo_class': 0}, 2: {'name': 'scratch', 'yolo_class': 1}, 3: {'name': 'crack', 'yolo_class': 2}, 4: {'name': 'glass_shatter', 'yolo_class': 3}, 5: {'name': 'lamp_broken', 'yolo_class': 4}, 6: {'name': 'tire_flat', 'yolo_class': 5}}\n",
                "DROP_COLUMNS = ['CLAIM_STATUS', 'CUSTOMER_NAME', 'SSN', 'ROUTING_NUMBER', 'ACCT_NUMBER', 'ADDRESS_LINE1', 'ADDRESS_LINE2', 'VENDOR_ID', 'TRANSACTION_ID']\n",
                "print(f'✓ Config loaded')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Load & clean\n",
                "df = pd.read_csv(KAGGLE_CSV)\n",
                "motor_df = df[df['INSURANCE_TYPE'] == 'Motor'].copy()\n",
                "motor_df['fraud_label'] = (motor_df['CLAIM_STATUS'] == 'D').astype(int)\n",
                "motor_df = motor_df.drop(columns=[c for c in DROP_COLUMNS if c in motor_df.columns])\n\n",
                "# CRITICAL FIX: Impute missing values\n",
                "if 'CITY' in motor_df.columns:\n",
                "    motor_df['CITY'] = motor_df['CITY'].fillna('Unknown')\n",
                "if 'INCIDENT_CITY' in motor_df.columns:\n",
                "    motor_df['INCIDENT_CITY'] = motor_df['INCIDENT_CITY'].fillna('Unknown')\n",
                "if 'CUSTOMER_EDUCATION_LEVEL' in motor_df.columns:\n",
                "    motor_df['CUSTOMER_EDUCATION_LEVEL'] = motor_df['CUSTOMER_EDUCATION_LEVEL'].fillna('Unknown')\n",
                "if 'AUTHORITY_CONTACTED' in motor_df.columns:\n",
                "    motor_df['AUTHORITY_CONTACTED'] = motor_df['AUTHORITY_CONTACTED'].fillna('None')\n\n",
                "print(f'✓ Loaded {len(motor_df)} Motor claims, fraud rate: {motor_df.fraud_label.mean():.1%}')\n",
                "display(motor_df.head(2))"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Stratified split\n",
                "train_df, temp_df = train_test_split(motor_df, test_size=0.30, stratify=motor_df['fraud_label'], random_state=RANDOM_SEED)\n",
                "val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df['fraud_label'], random_state=RANDOM_SEED)\n",
                "print(f'✓ Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Compute damage ratios\n",
                "def compute_damage_area_ratios(coco_json_path):\n",
                "    coco = COCO(str(coco_json_path))\n",
                "    return {img_id: min(sum(ann['area'] for ann in coco.loadAnns(coco.getAnnIds(imgIds=img_id))) / (coco.imgs[img_id]['width'] * coco.imgs[img_id]['height']), 1.0) for img_id in coco.imgs.keys()}\n\n",
                "train_ratios = compute_damage_area_ratios(CARDD_ROOT / 'annotations' / 'instances_train2017.json')\n",
                "val_ratios = compute_damage_area_ratios(CARDD_ROOT / 'annotations' / 'instances_val2017.json')\n",
                "test_ratios = compute_damage_area_ratios(CARDD_ROOT / 'annotations' / 'instances_test2017.json')\n",
                "print(f'✓ Computed damage ratios for {len(train_ratios)+len(val_ratios)+len(test_ratios)} images')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Link claims to images (within-split, severity-based buckets)\n",
                "severity_map = {'Minor Loss': 1, 'Major Loss': 2, 'Total Loss': 3}\n\n",
                "def link_split(df, image_paths, area_ratios):\n",
                "    df = df.copy()\n",
                "    image_ids = [int(p.stem) for p in image_paths]\n",
                "    \n",
                "    # Sort images by damage ratio and split into thirds\n",
                "    id_ratio_pairs = [(img_id, area_ratios.get(img_id, 0.0)) for img_id in image_ids]\n",
                "    id_ratio_pairs.sort(key=lambda x: x[1])\n",
                "    n, third = len(id_ratio_pairs), len(id_ratio_pairs) // 3\n",
                "    \n",
                "    low_dmg = [i for i, _ in id_ratio_pairs[:third]]\n",
                "    mid_dmg = [i for i, _ in id_ratio_pairs[third:2*third]]\n",
                "    high_dmg = [i for i, _ in id_ratio_pairs[2*third:]]\n",
                "    \n",
                "    # Ensure non-empty buckets\n",
                "    if not low_dmg: low_dmg = image_ids[:max(1, n//3)]\n",
                "    if not mid_dmg: mid_dmg = image_ids[max(1, n//3):max(2, 2*n//3)]\n",
                "    if not high_dmg: high_dmg = image_ids[max(2, 2*n//3):]\n",
                "    \n",
                "    # Map severity to damage bucket\n",
                "    def sample_by_severity(severity):\n",
                "        if severity == 'Minor Loss':\n",
                "            pool, n_samples = low_dmg, 1\n",
                "        elif severity == 'Major Loss':\n",
                "            pool, n_samples = mid_dmg, 2\n",
                "        else:\n",
                "            pool, n_samples = high_dmg, 3\n",
                "        return random.sample(pool, k=n_samples) if len(pool) >= n_samples else random.choices(pool, k=n_samples)\n",
                "    \n",
                "    df['linked_image_ids'] = df.apply(lambda row: sample_by_severity(row.get('INCIDENT_SEVERITY', 'Minor Loss')), axis=1)\n",
                "    df['linked_damage_ratios'] = df['linked_image_ids'].apply(lambda ids: [area_ratios.get(i, 0.0) for i in ids])\n",
                "    df['mean_damage_ratio'] = df['linked_damage_ratios'].apply(lambda r: sum(r)/len(r) if r else 0.0)\n",
                "    return df\n\n",
                "train_df = link_split(train_df, list((CARDD_ROOT/'train2017').glob('*.jpg')), train_ratios)\n",
                "val_df = link_split(val_df, list((CARDD_ROOT/'val2017').glob('*.jpg')), val_ratios)\n",
                "test_df = link_split(test_df, list((CARDD_ROOT/'test2017').glob('*.jpg')), test_ratios)\n",
                "print('✓ Claims linked to images')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Save processed data\n",
                "(OUTPUT_ROOT/'splits').mkdir(parents=True, exist_ok=True)\n",
                "full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)\n",
                "full_df['split'] = ['train']*len(train_df) + ['val']*len(val_df) + ['test']*len(test_df)\n",
                "full_df.to_parquet(OUTPUT_ROOT/'linked_claims.parquet', index=False)\n",
                "train_df.to_csv(OUTPUT_ROOT/'splits'/'train.csv', index=False)\n",
                "val_df.to_csv(OUTPUT_ROOT/'splits'/'val.csv', index=False)\n",
                "test_df.to_csv(OUTPUT_ROOT/'splits'/'test.csv', index=False)\n",
                "print('✓ Saved processed data')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Convert COCO → YOLO\n",
                "def convert_coco_to_yolo(split_name, coco_json_path):\n",
                "    coco = COCO(str(coco_json_path))\n",
                "    output_dir = OUTPUT_ROOT / 'yolo' / 'labels' / split_name\n",
                "    output_dir.mkdir(parents=True, exist_ok=True)\n",
                "    for img_id in coco.imgs.keys():\n",
                "        img_info, anns = coco.imgs[img_id], coco.loadAnns(coco.getAnnIds(imgIds=img_id))\n",
                "        img_w, img_h, img_stem = img_info['width'], img_info['height'], Path(img_info['file_name']).stem\n",
                "        lines = []\n",
                "        for ann in anns:\n",
                "            cls, x, y, w, h = CARDD_CATEGORIES[ann['category_id']]['yolo_class'], *ann['bbox']\n",
                "            lines.append(f\"{cls} {(x+w/2)/img_w:.6f} {(y+h/2)/img_h:.6f} {w/img_w:.6f} {h/img_h:.6f}\")\n",
                "        (output_dir / f'{img_stem}.txt').write_text('\\n'.join(lines)+'\\n' if lines else '')\n",
                "    print(f'  ✓ {split_name}: {len(coco.imgs)} labels')\n\n",
                "convert_coco_to_yolo('train', CARDD_ROOT/'annotations'/'instances_train2017.json')\n",
                "convert_coco_to_yolo('val', CARDD_ROOT/'annotations'/'instances_val2017.json')\n",
                "convert_coco_to_yolo('test', CARDD_ROOT/'annotations'/'instances_test2017.json')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# CRITICAL FIX: Create symlinks for YOLO (Linux/Colab)\n",
                "yolo_images_root = OUTPUT_ROOT / 'yolo' / 'images'\n",
                "for split_name, source_dir in [('train', 'train2017'), ('val', 'val2017'), ('test', 'test2017')]:\n",
                "    split_images_dir = yolo_images_root / split_name\n",
                "    split_images_dir.mkdir(parents=True, exist_ok=True)\n",
                "    for src_img in (CARDD_ROOT / source_dir).glob('*.jpg'):\n",
                "        dst_link = split_images_dir / src_img.name\n",
                "        if not dst_link.exists():\n",
                "            dst_link.symlink_to(src_img)\n",
                "    print(f'✓ {split_name}: {len(list(split_images_dir.glob(\"*.jpg\")))} symlinks (0 MB disk)')\n\n",
                "# Create data.yaml with images/ structure\n",
                "data_yaml = {'path': str((OUTPUT_ROOT/'yolo').absolute()), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test', 'nc': 6, 'names': ['dent', 'scratch', 'crack', 'glass_shatter', 'lamp_broken', 'tire_flat']}\n",
                "yaml_path = OUTPUT_ROOT / 'yolo' / 'data.yaml'\n",
                "with open(yaml_path, 'w') as f:\n",
                "    yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)\n",
                "print(f'✓ Saved {yaml_path}\\n✅ Data prep complete!')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Train YOLO\n",
                "MODEL_NAME, EPOCHS, IMG_SIZE, BATCH_SIZE = 'yolo11n.pt', 25, 640, 16\n",
                "DEVICE = '0' if IN_COLAB or IN_KAGGLE else 'cpu'\n",
                "print(f'Training: {MODEL_NAME}, {EPOCHS} epochs, batch {BATCH_SIZE}, device {DEVICE}')\n\n",
                "model = YOLO(MODEL_NAME)\n",
                "results = model.train(data=str(yaml_path), epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH_SIZE, device=DEVICE, project=str(WORKSPACE_ROOT/'artifacts'), name='yolo_cardd_v1', exist_ok=True, patience=10, save=True, plots=True, verbose=True)\n",
                "print('\\n✓ Training complete!')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Evaluate\n",
                "best_model = YOLO(str(WORKSPACE_ROOT/'artifacts'/'yolo_cardd_v1'/'weights'/'best.pt'))\n",
                "metrics = best_model.val(data=str(yaml_path), split='test', batch=BATCH_SIZE, device=DEVICE, plots=True)\n",
                "print(f\"\\nmAP50: {metrics.box.map50:.4f}, mAP50-95: {metrics.box.map:.4f}\")\n",
                "print('\\nPer-class mAP50:')\n",
                "for i, name in enumerate(['dent', 'scratch', 'crack', 'glass_shatter', 'lamp_broken', 'tire_flat']):\n",
                "    print(f'  {name:15s}: {metrics.box.maps[i]:.4f}')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Severity proxy evaluation\n",
                "predicted_ratios = {}\n",
                "for img_path in sorted((CARDD_ROOT/'test2017').glob('*.jpg')):\n",
                "    img_id = int(img_path.stem)\n",
                "    result = best_model.predict(str(img_path), verbose=False)[0]\n",
                "    if len(result.boxes) > 0:\n",
                "        img_h, img_w = result.orig_shape\n",
                "        total_area = sum((box[2]-box[0])*(box[3]-box[1]) for box in result.boxes.xyxy.cpu().numpy())\n",
                "        predicted_ratios[img_id] = min(total_area / (img_h*img_w), 1.0)\n",
                "    else:\n",
                "        predicted_ratios[img_id] = 0.0\n\n",
                "common_ids = set(predicted_ratios.keys()) & set(test_ratios.keys())\n",
                "y_true = [test_ratios[i] for i in common_ids]\n",
                "y_pred = [predicted_ratios[i] for i in common_ids]\n",
                "mae = mean_absolute_error(y_true, y_pred)\n",
                "print(f'\\nSeverity Proxy MAE: {mae:.4f}')\n\n",
                "plt.figure(figsize=(8,6))\n",
                "plt.scatter(y_true, y_pred, alpha=0.5, s=20)\n",
                "plt.plot([0,1],[0,1],'r--')\n",
                "plt.xlabel('Ground Truth')\n",
                "plt.ylabel('Predicted')\n",
                "plt.title(f'MAE={mae:.4f}')\n",
                "plt.savefig(WORKSPACE_ROOT/'artifacts'/'yolo_cardd_v1'/'severity_proxy.png', dpi=150)\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Export metrics\n",
                "metrics_dict = {'model': MODEL_NAME, 'epochs': EPOCHS, 'test_metrics': {'map50': float(metrics.box.map50), 'map50_95': float(metrics.box.map)}, 'per_class_map50': {name: float(metrics.box.maps[i]) for i, name in enumerate(['dent', 'scratch', 'crack', 'glass_shatter', 'lamp_broken', 'tire_flat'])}, 'severity_proxy': {'mae': float(mae)}}\n",
                "metrics_json_path = WORKSPACE_ROOT/'artifacts'/'yolo_cardd_v1'/'metrics.json'\n",
                "with open(metrics_json_path, 'w') as f:\n",
                "    json.dump(metrics_dict, f, indent=2)\n",
                "print(f'\\n✓ Saved {metrics_json_path}')\n",
                "print('\\n✅ Pipeline complete! Download best.pt and metrics.json')"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

# Save notebook
output_path = Path(__file__).parent.parent / "notebooks" / "01_data_prep_and_yolo_train.ipynb"
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    json.dump(notebook, f, indent=1)

print(f"✓ Generated {output_path}")
print("  - Fixed YOLO symlink structure (images/ + labels/ siblings)")
print("  - Added missing value imputation (CITY, INCIDENT_CITY, AUTHORITY_CONTACTED)")
print("  - Compact code cells for Colab/Kaggle")
