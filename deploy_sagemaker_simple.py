"""Simple SageMaker deployment script without Unicode issues"""
import boto3
import time
import json
from pathlib import Path

# Configuration
REGION = "us-east-1"
ACCOUNT_ID = "842175941577"
IMAGE_URI = f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/insurance-claims-vision:v9"
ROLE_ARN = f"arn:aws:iam::{ACCOUNT_ID}:role/LabRole"
S3_BUCKET = f"sagemaker-{REGION}-{ACCOUNT_ID}"
MODEL_NAME = "vision-detector-model"
ENDPOINT_CONFIG_NAME = "vision-detector-config"
ENDPOINT_NAME = "vision-detector-endpoint"

# Create clients
sagemaker = boto3.client("sagemaker", region_name=REGION)
runtime = boto3.client("sagemaker-runtime", region_name=REGION)
s3 = boto3.client("s3", region_name=REGION)

def main():
    print(f"[1] Creating SageMaker Model: {MODEL_NAME}")
    try:
        sagemaker.create_model(
            ModelName=MODEL_NAME,
            ExecutionRoleArn=ROLE_ARN,
            PrimaryContainer={
                "Image": IMAGE_URI,
                "Mode": "SingleModel"
            }
        )
        print(f"[OK] Model created")
    except Exception as e:
        if "already existing" in str(e):
            print(f"[OK] Model already exists, deleting and recreating...")
            sagemaker.delete_model(ModelName=MODEL_NAME)
            time.sleep(2)
            sagemaker.create_model(
                ModelName=MODEL_NAME,
                ExecutionRoleArn=ROLE_ARN,
                PrimaryContainer={
                    "Image": IMAGE_URI,
                    "Mode": "SingleModel"
                }
            )
            print(f"[OK] Model recreated")
        else:
            raise
    
    print(f"\n[2] Creating Endpoint Config: {ENDPOINT_CONFIG_NAME}")
    try:
        sagemaker.create_endpoint_config(
            EndpointConfigName=ENDPOINT_CONFIG_NAME,
            ProductionVariants=[{
                "VariantName": "AllTraffic",
                "ModelName": MODEL_NAME,
                "InstanceType": "ml.m5.large",
                "InitialInstanceCount": 1
            }],
            AsyncInferenceConfig={
                "OutputConfig": {
                    "S3OutputPath": f"s3://{S3_BUCKET}/async-inference/output/",
                    "S3FailurePath": f"s3://{S3_BUCKET}/async-inference/failures/"
                },
                "ClientConfig": {
                    "MaxConcurrentInvocationsPerInstance": 1
                }
            }
        )
        print(f"[OK] Endpoint config created")
    except Exception as e:
        if "already existing" in str(e):
            print(f"[OK] Endpoint config already exists, deleting and recreating...")
            sagemaker.delete_endpoint_config(EndpointConfigName=ENDPOINT_CONFIG_NAME)
            time.sleep(2)
            sagemaker.create_endpoint_config(
                EndpointConfigName=ENDPOINT_CONFIG_NAME,
                ProductionVariants=[{
                    "VariantName": "AllTraffic",
                    "ModelName": MODEL_NAME,
                    "InstanceType": "ml.m5.large",
                    "InitialInstanceCount": 1
                }],
                AsyncInferenceConfig={
                    "OutputConfig": {
                        "S3OutputPath": f"s3://{S3_BUCKET}/async-inference/output/",
                        "S3FailurePath": f"s3://{S3_BUCKET}/async-inference/failures/"
                    },
                    "ClientConfig": {
                        "MaxConcurrentInvocationsPerInstance": 1
                    }
                }
            )
            print(f"[OK] Endpoint config recreated")
        else:
            raise
    
    print(f"\n[3] Creating Async Endpoint: {ENDPOINT_NAME}")
    try:
        sagemaker.create_endpoint(
            EndpointName=ENDPOINT_NAME,
            EndpointConfigName=ENDPOINT_CONFIG_NAME
        )
        print(f"[OK] Endpoint creation initiated")
    except sagemaker.exceptions.ResourceInUse:
        print(f"[OK] Endpoint already exists")
    
    print(f"\n[4] Waiting for endpoint to be InService (this may take 5-8 minutes)...")
    waiter = sagemaker.get_waiter("endpoint_in_service")
    start_wait = time.time()
    waiter.wait(
        EndpointName=ENDPOINT_NAME,
        WaiterConfig={"Delay": 30, "MaxAttempts": 20}
    )
    wait_time = time.time() - start_wait
    print(f"[OK] Endpoint InService after {wait_time:.0f} seconds")
    
    print(f"\n[5] Setup complete!")
    print(f"    Endpoint: {ENDPOINT_NAME}")
    print(f"    Model: {MODEL_NAME}")
    print(f"    Instance: ml.m5.large")
    print(f"    Output S3: s3://{S3_BUCKET}/async-inference/output/")
    
    # Test invocation
    test_image = "Dataset/CarDD_release/CarDD_COCO/test2017/000012.jpg"
    if Path(test_image).exists():
        print(f"\n[6] Testing with image: {test_image}")
        with open(test_image, "rb") as f:
            image_bytes = f.read()
        
        start_invoke = time.time()
        response = runtime.invoke_endpoint_async(
            EndpointName=ENDPOINT_NAME,
            InputLocation=f"s3://{S3_BUCKET}/async-inference/input/test.jpg",
            ContentType="image/jpeg"
        )
        
        # Upload test image to S3
        s3.put_object(
            Bucket=S3_BUCKET,
            Key="async-inference/input/test.jpg",
            Body=image_bytes
        )
        
        output_location = response["OutputLocation"]
        print(f"[OK] Invocation submitted")
        print(f"    Output will be at: {output_location}")
        
        # Poll for result
        output_key = output_location.replace(f"s3://{S3_BUCKET}/", "")
        print(f"\n[7] Polling for result (timeout 120s)...")
        for i in range(24):  # 24 * 5s = 120s
            try:
                result = s3.get_object(Bucket=S3_BUCKET, Key=output_key)
                result_json = json.loads(result["Body"].read())
                invoke_time = time.time() - start_invoke
                print(f"[OK] Result received after {invoke_time:.0f} seconds")
                print(f"\nVisionResult Summary:")
                print(f"  Claim ID: {result_json.get('claim_id')}")
                print(f"  Status: {result_json.get('status')}")
                print(f"  Detections: {sum(len(img.get('detections', [])) for img in result_json.get('images', []))}")
                print(f"  Confidence: {result_json.get('overall_confidence')}")
                print(f"  Processing Time: {result_json.get('processing_time_ms')}ms")
                break
            except s3.exceptions.NoSuchKey:
                time.sleep(5)
                print(f"  ...waiting ({(i+1)*5}s elapsed)")
        else:
            print(f"[WARN] Result not ready after 120s timeout")

if __name__ == "__main__":
    main()
