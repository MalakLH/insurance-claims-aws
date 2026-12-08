"""
Quick smoke test for vision inference with real YOLOv11n weights.
Tests end-to-end inference on a CarDD test image.
"""

import json
import time
from pathlib import Path

from src.vision.detector import DamageDetector

# Paths
WEIGHTS = "artifacts/yolo_cardd_v1/weights/best.pt"
TEST_IMAGE = "Dataset/CarDD_release/CarDD_COCO/test2017/000012.jpg"

def main():
    print("=" * 60)
    print("VISION INFERENCE SMOKE TEST")
    print("=" * 60)
    
    # Check files exist
    if not Path(WEIGHTS).exists():
        print(f"❌ Model weights not found: {WEIGHTS}")
        return False
    
    if not Path(TEST_IMAGE).exists():
        print(f"❌ Test image not found: {TEST_IMAGE}")
        return False
    
    print(f"✅ Weights: {WEIGHTS}")
    print(f"✅ Test image: {TEST_IMAGE}")
    print()
    
    # Initialize detector
    print("Loading detector...")
    start_load = time.time()
    detector = DamageDetector(WEIGHTS)
    load_time = (time.time() - start_load) * 1000
    
    if not detector.is_loaded:
        print("❌ Detector failed to load")
        return False
    
    print(f"✅ Detector loaded in {load_time:.0f}ms")
    print()
    
    # Run inference
    print("Running inference...")
    start_inference = time.time()
    result = detector.detect(
        claim_id="smoke_test_001",
        image_sources=[str(TEST_IMAGE)]
    )
    inference_time = (time.time() - start_inference) * 1000
    
    print(f"✅ Inference completed in {inference_time:.0f}ms")
    print()
    
    # Display results
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Claim ID: {result.claim_id}")
    print(f"Status: {result.status}")
    print(f"Model Version: {result.model_version}")
    print(f"Processing Time: {result.processing_time_ms}ms")
    print(f"Overall Confidence: {result.overall_confidence:.3f}" if result.overall_confidence else "Overall Confidence: None")
    print(f"Images Processed: {len(result.images)}")
    print()
    
    if result.warnings:
        print("⚠️  Warnings:")
        for warning in result.warnings:
            print(f"  - {warning}")
        print()
    
    # Show detections
    total_detections = sum(len(img.detections) for img in result.images)
    print(f"Total Detections: {total_detections}")
    print()
    
    if total_detections > 0:
        print("Detections by Image:")
        for i, img_result in enumerate(result.images, 1):
            print(f"\n  Image {i}: {img_result.image.uri}")
            print(f"    Status: {img_result.status}")
            print(f"    Detections: {len(img_result.detections)}")
            
            for j, det in enumerate(img_result.detections, 1):
                bbox = det.bounding_box
                print(f"      {j}. {det.damage_type.upper()} (confidence: {det.confidence:.3f})")
                print(f"         Box: [{bbox.x_min:.3f}, {bbox.y_min:.3f}] → [{bbox.x_max:.3f}, {bbox.y_max:.3f}]")
                print(f"         Area: {bbox.area:.4f}")
    
    print()
    print("=" * 60)
    
    # Validate contract compliance
    try:
        from src.contracts.vision import VisionResult
        VisionResult.model_validate(result.model_dump())
        print("✅ Contract validation: PASSED")
    except Exception as e:
        print(f"❌ Contract validation: FAILED - {e}")
        return False
    
    # Success checks
    print()
    print("SMOKE TEST CHECKS:")
    checks = [
        (result.status.lower() == "success", "Status is SUCCESS"),
        (result.model_version == "yolo_cardd_v1", "Model version correct"),
        (len(result.images) == 1, "One image processed"),
        (result.processing_time_ms > 0, "Processing time recorded"),
        (result.images[0].status.lower() == "success", "Image processed successfully"),
    ]
    
    all_passed = True
    for passed, description in checks:
        status = "✅" if passed else "❌"
        print(f"{status} {description}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("🎉 SMOKE TEST PASSED!")
        print()
        print(f"Performance Summary:")
        print(f"  - Model load: {load_time:.0f}ms")
        print(f"  - Inference: {inference_time:.0f}ms")
        print(f"  - Total: {load_time + inference_time:.0f}ms")
        return True
    else:
        print("❌ SMOKE TEST FAILED")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
