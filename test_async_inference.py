"""
Test SageMaker async inference with proper S3 upload/download flow.
"""
import boto3
import json
import time
from pathlib import Path

# Configuration
REGION = "us-east-1"
ENDPOINT_NAME = "vision-detector-endpoint"
BUCKET = "sagemaker-us-east-1-842175941577"
INPUT_PREFIX = "async-inference/input/"
OUTPUT_PREFIX = "async-inference/output/"
TEST_IMAGE = "Dataset/CarDD_release/CarDD_COCO/test2017/000012.jpg"

def main():
    s3 = boto3.client("s3", region_name=REGION)
    runtime = boto3.client("sagemaker-runtime", region_name=REGION)
    
    # 1. Upload test image to S3
    print(f"[1] Uploading {TEST_IMAGE} to S3...")
    image_key = f"{INPUT_PREFIX}test-{int(time.time())}.jpg"
    s3.upload_file(TEST_IMAGE, BUCKET, image_key)
    input_uri = f"s3://{BUCKET}/{image_key}"
    print(f"[OK] Uploaded to {input_uri}")
    
    # 2. Invoke async endpoint
    print(f"[2] Invoking endpoint {ENDPOINT_NAME}...")
    start_time = time.time()
    response = runtime.invoke_endpoint_async(
        EndpointName=ENDPOINT_NAME,
        InputLocation=input_uri
    )
    output_uri = response["OutputLocation"]
    invocation_time = time.time() - start_time
    print(f"[OK] Invocation submitted in {invocation_time:.3f}s")
    print(f"    Output: {output_uri}")
    
    # Extract output key from URI
    output_key = output_uri.replace(f"s3://{BUCKET}/", "")
    
    # 3. Poll for result
    print(f"[3] Polling for result (timeout 120s)...")
    poll_start = time.time()
    max_wait = 120
    
    while time.time() - poll_start < max_wait:
        try:
            obj = s3.get_object(Bucket=BUCKET, Key=output_key)
            result_json = json.loads(obj["Body"].read().decode("utf-8"))
            total_time = time.time() - start_time
            
            print(f"[OK] Result received after {total_time:.1f}s total")
            print(f"    Cold start: {invocation_time:.3f}s")
            print(f"    Processing: {total_time - invocation_time:.3f}s")
            print("\n=== VisionResult ===")
            print(json.dumps(result_json, indent=2))
            
            # Validate contract
            assert result_json["status"] in ["success", "failed", "SUCCESS", "FAILED"], f"Invalid status: {result_json['status']}"
            if result_json["status"] in ["success", "SUCCESS"]:
                assert "images" in result_json, "Missing 'images' field"
                assert isinstance(result_json["images"], list), "'images' must be a list"
                print(f"\n[OK] Contract validation PASSED")
                print(f"     Images processed: {len(result_json['images'])}")
                total_detections = sum(len(img.get("detections", [])) for img in result_json["images"])
                print(f"     Total detections: {total_detections}")
                for img_idx, img in enumerate(result_json["images"]):
                    for det_idx, det in enumerate(img.get("detections", [])[:3]):
                        print(f"     [{img_idx+1}.{det_idx+1}] {det['damage_type']}: {det['confidence']:.3f}")
            
            return 0
            
        except s3.exceptions.NoSuchKey:
            elapsed = time.time() - poll_start
            if int(elapsed) % 10 == 0 and int(elapsed) > 0:
                print(f"  ...waiting ({int(elapsed)}s elapsed)")
            time.sleep(2)
        except Exception as e:
            print(f"[ERROR] {e}")
            return 1
    
    print(f"[WARN] Result not ready after {max_wait}s timeout")
    return 1

if __name__ == "__main__":
    exit(main())
