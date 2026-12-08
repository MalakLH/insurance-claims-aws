"""
Select 6 diverse test images from CarDD dataset covering different damage types.
"""
import json
from collections import defaultdict

# Load annotations
with open("Dataset/CarDD_release/CarDD_COCO/annotations/instances_test2017.json") as f:
    data = json.load(f)

# Build category mapping
categories = {c["id"]: c["name"] for c in data["categories"]}
print("Available damage types:", categories)

# Build image damage mapping
image_damages = defaultdict(list)
for ann in data["annotations"]:
    image_id = ann["image_id"]
    damage_type = categories[ann["category_id"]]
    area = ann["area"]
    image_damages[image_id].append({"type": damage_type, "area": area})

# Find images for each damage type (single damage + multi-damage)
damage_examples = {
    "tire_flat": [],
    "glass_shatter": [],
    "dent": [],
    "scratch": [],
    "lamp_broken": [],
    "crack": [],
    "multi_damage": []
}

for image_id, damages in image_damages.items():
    if len(damages) == 1:
        damage_type = damages[0]["type"].replace(" ", "_")
        area = damages[0]["area"]
        if damage_type in damage_examples:
            damage_examples[damage_type].append({
                "image_id": image_id,
                "area": area,
                "damages": damages
            })
    elif len(damages) >= 3:
        total_area = sum(d["area"] for d in damages)
        damage_examples["multi_damage"].append({
            "image_id": image_id,
            "area": total_area,
            "damages": damages
        })

# Select diverse cases
selected = []

# 1. Tire flat (minor severity)
tire_flat = sorted(damage_examples["tire_flat"], key=lambda x: x["area"])
if tire_flat:
    selected.append({
        "name": "Minor - Tire Flat",
        "image_id": tire_flat[0]["image_id"],
        "damages": tire_flat[0]["damages"],
        "severity": "minor"
    })

# 2. Glass shatter (severe)
glass_shatter = sorted(damage_examples["glass_shatter"], key=lambda x: x["area"], reverse=True)
if glass_shatter:
    selected.append({
        "name": "Severe - Glass Shatter",
        "image_id": glass_shatter[0]["image_id"],
        "damages": glass_shatter[0]["damages"],
        "severity": "severe"
    })

# 3. Dent (moderate)
dent = sorted(damage_examples["dent"], key=lambda x: x["area"])
if dent and len(dent) > len(dent)//2:
    selected.append({
        "name": "Moderate - Dent",
        "image_id": dent[len(dent)//2]["image_id"],
        "damages": dent[len(dent)//2]["damages"],
        "severity": "moderate"
    })

# 4. Scratch (minor)
scratch = sorted(damage_examples["scratch"], key=lambda x: x["area"])
if scratch:
    selected.append({
        "name": "Minor - Scratch",
        "image_id": scratch[0]["image_id"],
        "damages": scratch[0]["damages"],
        "severity": "minor"
    })

# 5. Lamp broken (moderate)
lamp_broken = sorted(damage_examples["lamp_broken"], key=lambda x: x["area"], reverse=True)
if lamp_broken:
    selected.append({
        "name": "Moderate - Lamp Broken",
        "image_id": lamp_broken[0]["image_id"],
        "damages": lamp_broken[0]["damages"],
        "severity": "moderate"
    })

# 6. Multi-damage collision (severe)
multi_damage = sorted(damage_examples["multi_damage"], key=lambda x: x["area"], reverse=True)
if multi_damage:
    selected.append({
        "name": "Severe - Multi-Damage",
        "image_id": multi_damage[0]["image_id"],
        "damages": multi_damage[0]["damages"],
        "severity": "severe"
    })

# Get image filenames
image_map = {img["id"]: img["file_name"] for img in data["images"]}

print("\n=== SELECTED 6 DIVERSE TEST CASES ===\n")
for i, case in enumerate(selected, 1):
    filename = image_map.get(case["image_id"], "unknown")
    damage_summary = ", ".join([f"{d['type']} ({d['area']:.0f}px²)" for d in case["damages"]])
    print(f"{i}. {case['name']}")
    print(f"   File: {filename} (ID: {case['image_id']})")
    print(f"   Damages: {damage_summary}")
    print()

# Output as JSON for the batch script
output = []
for case in selected:
    filename = image_map.get(case["image_id"], "unknown")
    output.append({
        "filename": filename,
        "image_id": case["image_id"],
        "name": case["name"],
        "severity": case["severity"],
        "damages": case["damages"]
    })

with open("outputs/selected_test_cases.json", "w") as f:
    json.dump(output, f, indent=2)

print("✓ Saved to outputs/selected_test_cases.json")
