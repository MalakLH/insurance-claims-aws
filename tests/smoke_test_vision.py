#!/usr/bin/env python3
"""
Standalone smoke test for Vision Inference Module.

Loads the real YOLOv11n model and runs inference on a test image,
then prints the VisionResult as JSON.
"""

import glob
import json
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.vision.detector import DEFAULT_WEIGHTS, detect_damage, load_model


def main():
    print("=== Vision Inference Smoke Test ===\n")

    # Check if weights exist
    weights_path = Path(DEFAULT_WEIGHTS)
    if not weights_path.exists():
        print(f"✗ Model weights not found at: {DEFAULT_WEIGHTS}")
        print("Please ensure the model is trained and weights are available.")
        sys.exit(1)

    print(f"✓ Found model weights: {DEFAULT_WEIGHTS}")

    # Load model
    print("\nLoading YOLO model...")
    model = load_model(DEFAULT_WEIGHTS)
    if model is None:
        print("✗ Failed to load model")
        sys.exit(1)

    print("✓ Model loaded successfully")

    # Find test image
    test_image_dir = project_root / "data" / "processed" / "yolo" / "images" / "test"
    if not test_image_dir.exists():
        print(f"\n⚠ Test image directory not found: {test_image_dir}")
        print("Searching for any .jpg file in workspace...")

        # Search for any jpg in project
        jpg_files = list(project_root.glob("**/*.jpg"))
        if not jpg_files:
            print("✗ No .jpg images found in project")
            sys.exit(1)

        test_image = str(jpg_files[0])
    else:
        # Find first .jpg in test directory
        jpg_files = list(test_image_dir.glob("*.jpg"))
        if not jpg_files:
            print(f"✗ No test images found in {test_image_dir}")
            sys.exit(1)

        test_image = str(jpg_files[0])

    print(f"\n✓ Using test image: {test_image}")

    # Run inference
    print("\nRunning damage detection...")
    result = detect_damage(
        claim_id="smoke-test",
        image_sources=[test_image],
        model=model,
    )

    # Print results
    print("\n" + "=" * 60)
    print("=== INFERENCE RESULT ===")
    print("=" * 60)
    print(json.dumps(result.model_dump(mode="json"), indent=2))

    print("\n" + "=" * 60)
    print("=== SUMMARY ===")
    print("=" * 60)
    print(f"Status: {result.status}")
    print(f"Processing Time: {result.processing_time_ms}ms")
    print(f"Images Processed: {len(result.images)}")

    if result.images:
        total_detections = sum(len(img.detections) for img in result.images)
        print(f"Total Detections: {total_detections}")

        if total_detections > 0:
            print("\nDetected Damage Types:")
            for img in result.images:
                for detection in img.detections:
                    print(
                        f"  - {detection.damage_type.value}: "
                        f"{detection.confidence:.3f} confidence"
                    )

    if result.overall_confidence:
        print(f"\nOverall Confidence: {result.overall_confidence:.3f}")

    print("\n✓ Smoke test completed successfully!")


if __name__ == "__main__":
    main()
