# Malak's AWS Deployment & Integration Guide

**Complete step-by-step guide for deploying the Multimodal Insurance Claims ML Pipeline to your AWS account and integrating it with the GenAI orchestration layer.**

---

## 📋 Table of Contents

1. [Prerequisites & IAM Setup](#part-a-prerequisites--iam-setup)
2. [Deploy Scoring Lambda](#part-b1-deploy-scoring-lambda)
3. [Deploy & Teardown SageMaker Vision Endpoint](#part-b2-deploy--teardown-sagemaker-vision-endpoint)
4. [Run End-to-End Verification](#part-b3-run-end-to-end-verification)
5. [Input/Output JSON Contracts](#part-c-inputoutput-json-contracts-for-step-functions)
6. [What to Build Next](#part-d-what-you-need-to-build-to-complete-the-project)

---

## Part A: Prerequisites & IAM Setup

### 1. AWS Account & Region

- **Account**: AWS Learner Lab or personal AWS account
- **Region**: `us-east-1` (all commands assume this region)
- **Estimated Cost**: ~$0.015 per E2E claim test ($0.012 SageMaker + $0.0000002 Lambda)

### 2. AWS CLI Configuration

Install and configure AWS CLI with your credentials:

```bash
# Check AWS CLI is installed
aws --version

# Configure credentials (if not using Learner Lab)
aws configure
# AWS Access Key ID: <your-access-key>
# AWS Secret Access Key: <your-secret-key>
# Default region name: us-east-1
# Default output format: json
```

**For AWS Learner Lab**:
1. Click "Start Lab" and wait for green status
2. Click "AWS Details" → "Show" → Copy credentials
3. Update `~/.aws/credentials`:

```ini
[default]
aws_access_key_id = <your-access-key>
aws_secret_access_key = <your-secret-key>
aws_session_token = <your-session-token>
region = us-east-1
```

### 3. Get Your Account ID & LabRole ARN

```bash
# Get account ID
aws sts get-caller-identity --query Account --output text
# Example output: 842175941577

# Construct LabRole ARN (for Learner Lab)
# Format: arn:aws:iam::<ACCOUNT_ID>:role/LabRole
# Example: arn:aws:iam::842175941577:role/LabRole
```

**Save these values** - you'll need them for ECR image URIs and Lambda configuration.

### 4. Docker Desktop Setup

Install Docker Desktop and **disable containerd image store** (required for SageMaker/Lambda compatibility):

1. Open Docker Desktop → Settings → Features in development
2. **Uncheck** "Use containerd for pulling and storing images"
3. Restart Docker Desktop

**Alternative**: Use `--oci-mediatypes=false --provenance=false` flags in all `docker buildx build` commands.

### 5. Install Python Dependencies (Local Testing)

```bash
cd insurance-claims-aws-main
pip install -r requirements.txt
```

---

## Part B1: Deploy Scoring Lambda

The scoring Lambda is **serverless** ($0 idle cost) and processes fraud + severity scoring in ~250ms.

### Option A: Automated Deployment Script (Recommended)

```bash
python scripts/deploy_scoring_lambda.py
```

**What it does**:
1. Builds `docker/scoring/Dockerfile` with `--only-binary=:all:` flag (forces pre-compiled wheels, 60s build)
2. Creates ECR repository `insurance-claims-scoring` if it doesn't exist
3. Pushes Docker image as `:v3` tag
4. Creates Lambda function `insurance-claims-scoring-fn` with LabRole
5. Waits for function to become Active
6. Runs test invocation

**Expected output**:
```
[OK] Lambda function created: insurance-claims-scoring-fn
[OK] Test invocation successful: fraud_score=0.060 (6.0%)
```

### Option B: Manual CLI Deployment

#### Step 1: Build Docker Image

```bash
# Navigate to project root
cd insurance-claims-aws-main

# Build for Linux/amd64 with binary-only wheels
docker buildx build \
  --platform linux/amd64 \
  --provenance=false \
  --load \
  -t scoring-lambda:v3 \
  -f docker/scoring/Dockerfile \
  .
```

**Key flags**:
- `--platform linux/amd64`: Lambda runs on x86_64
- `--only-binary=:all:` (in Dockerfile): Prevents scipy/SHAP from compiling from source (reduces build time from 10+ minutes to <60 seconds)
- `--provenance=false`: Ensures Docker v2 schema 2 manifest (required for Lambda)

**Expected build time**: ~60 seconds

#### Step 2: Create ECR Repository

```bash
# Replace <ACCOUNT_ID> with your AWS account ID
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export REGION=us-east-1

# Create ECR repository
aws ecr create-repository \
  --repository-name insurance-claims-scoring \
  --region $REGION \
  --image-scanning-configuration scanOnPush=true
```

#### Step 3: Push Image to ECR

```bash
# Login to ECR
aws ecr get-login-password --region $REGION | \
  docker login --username AWS --password-stdin \
  $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com

# Tag image
docker tag scoring-lambda:v3 \
  $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/insurance-claims-scoring:v3

# Push image (may take 5-10 minutes depending on internet speed)
docker push $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/insurance-claims-scoring:v3
```

**Expected image size**: ~738 MB

#### Step 4: Create Lambda Function

```bash
# Create Lambda function from container image
aws lambda create-function \
  --function-name insurance-claims-scoring-fn \
  --package-type Image \
  --code ImageUri=$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/insurance-claims-scoring:v3 \
  --role arn:aws:iam::$ACCOUNT_ID:role/LabRole \
  --timeout 60 \
  --memory-size 1024 \
  --environment Variables={ARTIFACTS_DIR=/var/task/artifacts/fraud_xgb_v1} \
  --region $REGION
```

**Wait for Active status** (~15 seconds):
```bash
aws lambda wait function-active \
  --function-name insurance-claims-scoring-fn \
  --region $REGION
```

#### Step 5: Test Lambda Function

Create `test_payload.json`:
```json
{
  "claim": {
    "external_claim_number": "TEST-001",
    "accident_date": "2024-11-15",
    "date_reported": "2024-11-16",
    "accident_location": "San Francisco, CA",
    "claimed_amount": 5000.0,
    "police_report_available": true,
    "injuries_reported": false
  },
  "vision_result": {
    "claim_id": "TEST_001",
    "status": "success",
    "model_version": "yolo_v1",
    "schema_version": "1.0",
    "processing_time_ms": 1200,
    "images": [{
      "image": {"bucket": "test", "key": "test.jpg"},
      "status": "success",
      "detections": [{
        "damage_type": "dent",
        "confidence": 0.85,
        "bounding_box": {"x_min": 0.3, "y_min": 0.4, "x_max": 0.5, "y_max": 0.6}
      }],
      "warnings": []
    }],
    "warnings": []
  }
}
```

Invoke Lambda:
```bash
aws lambda invoke \
  --function-name insurance-claims-scoring-fn \
  --payload file://test_payload.json \
  --region $REGION \
  response.json

# View response
cat response.json | python -m json.tool
```

**Expected response**:
```json
{
  "statusCode": 200,
  "body": "{\"status\":\"success\",\"claim_id\":\"TEST_001\",\"severity\":{\"score\":0.051,\"level\":\"low\"},\"fraud\":{\"score\":0.042,\"risk_factors\":[\"Premium level (-0.47)\",\"..."]}}"
}
```

### AWS Console Verification

1. Go to **AWS Lambda Console** → Functions
2. Find `insurance-claims-scoring-fn`
3. Click on it → **Test** tab
4. Create new test event with the JSON from `test_payload.json` above
5. Click **Test** button
6. Verify response shows `statusCode: 200` and fraud score

**Cost**: $0 when idle (no charges until invoked)

---

## Part B2: Deploy & Teardown SageMaker Vision Endpoint

The vision endpoint runs on `ml.m5.large` (**$0.115/hour**) so **teardown immediately when idle** to protect Learner Lab credits.

### Option A: Automated Deployment Script (Recommended)

```bash
python scripts/deploy_vision_sagemaker.py
```

**What it does**:
1. Builds `docker/vision/Dockerfile` with libgl1 + bash wrapper
2. Pushes to ECR `insurance-claims-vision:v9`
3. Creates SageMaker model, endpoint config, async endpoint
4. Waits for InService status (~3 minutes)

**Expected output**:
```
[OK] Endpoint InService: insurance-claims-vision-<timestamp>
[INFO] ml.m5.large: $0.115/hour
[WARN] Run scripts/cleanup_vision_sagemaker.py when done!
```

### Option B: Manual CLI Deployment

#### Step 1: Build Vision Docker Image

```bash
# Build with SageMaker-specific fixes
docker buildx build \
  --builder sm-v2-builder \
  --platform linux/amd64 \
  --output "type=image,name=$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/insurance-claims-vision:v9,push=true,oci-mediatypes=false" \
  --provenance=false \
  -f docker/vision/Dockerfile \
  .
```

**Key components** (already in Dockerfile):
- `libgl1`: Required for OpenCV headless operation
- Bash wrapper `/start.sh`: Handles SageMaker's `serve` argument
- Magic byte detection: Handles raw JPEG payloads from async invocations

#### Step 2: Create SageMaker Model

```bash
export MODEL_NAME=insurance-claims-vision-$(date +%s)
export IMAGE_URI=$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/insurance-claims-vision:v9

aws sagemaker create-model \
  --model-name $MODEL_NAME \
  --execution-role-arn arn:aws:iam::$ACCOUNT_ID:role/LabRole \
  --primary-container Image=$IMAGE_URI,Mode=SingleModel \
  --region $REGION
```

#### Step 3: Create Endpoint Config (Async)

```bash
export ENDPOINT_CONFIG_NAME=$MODEL_NAME-config

aws sagemaker create-endpoint-config \
  --endpoint-config-name $ENDPOINT_CONFIG_NAME \
  --production-variants \
    VariantName=AllTraffic,ModelName=$MODEL_NAME,InstanceType=ml.m5.large,InitialInstanceCount=1 \
  --async-inference-config \
    OutputConfig={S3OutputPath=s3://sagemaker-$REGION-$ACCOUNT_ID/async-inference/output/},ClientConfig={MaxConcurrentInvocationsPerInstance=1} \
  --region $REGION
```

#### Step 4: Create Endpoint

```bash
export ENDPOINT_NAME=$MODEL_NAME-endpoint

aws sagemaker create-endpoint \
  --endpoint-name $ENDPOINT_NAME \
  --endpoint-config-name $ENDPOINT_CONFIG_NAME \
  --region $REGION
```

**Wait for InService** (~3-5 minutes):
```bash
aws sagemaker wait endpoint-in-service \
  --endpoint-name $ENDPOINT_NAME \
  --region $REGION
```

#### Step 5: Test Async Invocation

```bash
# Upload test image to S3
aws s3 cp Dataset/CarDD_release/CarDD_COCO/test2017/000012.jpg \
  s3://sagemaker-$REGION-$ACCOUNT_ID/async-inference/input/test.jpg

# Invoke async endpoint
aws sagemaker-runtime invoke-endpoint-async \
  --endpoint-name $ENDPOINT_NAME \
  --input-location s3://sagemaker-$REGION-$ACCOUNT_ID/async-inference/input/test.jpg \
  --content-type image/jpeg \
  --region $REGION \
  output.json

# Get output location
OUTPUT_LOCATION=$(cat output.json | python -c "import sys, json; print(json.load(sys.stdin)['OutputLocation'])")
echo "Output will be at: $OUTPUT_LOCATION"

# Wait and download result (~2-3 seconds)
sleep 3
aws s3 cp $OUTPUT_LOCATION result.json
cat result.json | python -m json.tool
```

**Expected output** (`result.json`):
```json
{
  "status": "success",
  "claim_id": "...",
  "model_version": "yolo_cardd_v1",
  "images": [{
    "detections": [{
      "damage_type": "tire_flat",
      "confidence": 0.772,
      "bounding_box": {...}
    }]
  }]
}
```

### AWS Console Verification

1. Go to **Amazon SageMaker Console** → Inference → Endpoints
2. Find your endpoint (name starts with `insurance-claims-vision-`)
3. Verify **Status = InService**
4. Check **Instance type = ml.m5.large**
5. Note the **hourly cost**: $0.115/hour

### ⚠️ MANDATORY: Teardown When Idle

**Always run cleanup when not actively testing** to avoid Learner Lab credit depletion:

```bash
# Option A: Automated script
python scripts/cleanup_vision_sagemaker.py

# Option B: Manual CLI
aws sagemaker delete-endpoint --endpoint-name $ENDPOINT_NAME --region $REGION
aws sagemaker delete-endpoint-config --endpoint-config-name $ENDPOINT_CONFIG_NAME --region $REGION
aws sagemaker delete-model --model-name $MODEL_NAME --region $REGION
```

**Verification**:
```bash
aws sagemaker list-endpoints --region $REGION
# Should show empty or only Deleting status
```

---

## Part B3: Run End-to-End Verification

### Full E2E Test (SageMaker + Lambda)

Requires **both services deployed**:

```bash
python scripts/manual_aws_visual_e2e.py
```

**What it does**:
1. Deploys temporary SageMaker async endpoint
2. Uploads `Dataset/CarDD_release/CarDD_COCO/test2017/000012.jpg` to S3
3. Invokes SageMaker async, polls for VisionResult
4. Invokes Lambda with VisionResult + high-mismatch claim
5. Draws annotated image with YOLO boxes + fraud scores
6. Saves to `outputs/e2e_aws_result.jpg` and opens automatically
7. **Guaranteed cleanup** of SageMaker endpoint (try/finally block)

**Expected output**:
```
[OK] Endpoint InService after 176.2s
[OK] Result received after 3.4s
     Detected 1 damages: tire_flat (77%)
[OK] Lambda responded in 781ms
     Fraud: 5.8% | Severity: LOW (12%)
[OK] Saved to outputs/e2e_aws_result.jpg
[OK] Endpoint deleted (cleanup complete)
```

**Cost**: ~$0.015 per run

### Batch Comparison (Lambda Only, No SageMaker)

Tests 6 diverse cases against live Lambda without deploying SageMaker:

```bash
python scripts/batch_lambda_comparison.py
```

**What it does**:
1. Runs local YOLO on 6 test images
2. Invokes live Lambda `insurance-claims-scoring-fn` for each
3. Generates annotated images with fraud scores
4. Creates 2×3 grid collage `outputs/batch_comparison/all_cases_grid.jpg`

**Expected output**:
```
[1/6] Processing: Minor - Tire Flat
      Fraud: 4.2% 🟢 LOW
[4/6] Processing: Minor - Scratch ($18.5K + 0% damage)
      Fraud: 35.0% 🟡 MEDIUM ← Mismatch guardrail triggered!
✓ Processed 6 test cases
✓ Grid collage saved to: outputs/batch_comparison/all_cases_grid.jpg
💰 Estimated Cost: ~$0.000001 (virtually $0)
```

**Cost**: Virtually $0 (Lambda-only, no SageMaker)

---

## Part C: Input/Output JSON Contracts for Step Functions

Use these exact schemas when building the Step Functions state machine.

### C1: S3 Image Upload → SageMaker Async Invocation

**Input to SageMaker `InvokeEndpointAsync`**:

```json
{
  "EndpointName": "insurance-claims-vision-<timestamp>-endpoint",
  "InputLocation": "s3://sagemaker-us-east-1-<ACCOUNT_ID>/async-inference/input/<claim_id>.jpg",
  "ContentType": "image/jpeg"
}
```

**SageMaker Async Output** (S3 JSON file at `OutputLocation`):

```json
{
  "schema_version": "1.0",
  "claim_id": "CLM-12345",
  "status": "success",
  "model_version": "yolo_cardd_v1",
  "images": [
    {
      "image": {
        "bucket": "sagemaker-us-east-1-<ACCOUNT_ID>",
        "key": "async-inference/input/<claim_id>.jpg"
      },
      "status": "success",
      "detections": [
        {
          "damage_type": "dent",
          "confidence": 0.841,
          "bounding_box": {
            "x_min": 0.3012,
            "y_min": 0.4123,
            "x_max": 0.5234,
            "y_max": 0.6456
          }
        },
        {
          "damage_type": "scratch",
          "confidence": 0.763,
          "bounding_box": {
            "x_min": 0.1234,
            "y_min": 0.5678,
            "x_max": 0.3456,
            "y_max": 0.7890
          }
        }
      ],
      "warnings": []
    }
  ],
  "overall_confidence": 0.841,
  "warnings": [],
  "processing_time_ms": 1083
}
```

**Field Definitions**:
- `claim_id`: Unique claim identifier (string, matches your policy system)
- `status`: `"success"` or `"failed"`
- `model_version`: `"yolo_cardd_v1"` (fixed)
- `detections[]`:
  - `damage_type`: One of `"dent"`, `"scratch"`, `"crack"`, `"glass_shatter"`, `"lamp_broken"`, `"tire_flat"`
  - `confidence`: Float in [0, 1], higher = more confident
  - `bounding_box`: Normalized coordinates (0-1), `x_min < x_max`, `y_min < y_max`

### C2: Lambda Scoring Input

**Input to `insurance-claims-scoring-fn` Lambda**:

```json
{
  "claim": {
    "external_claim_number": "CLM-12345",
    "accident_date": "2024-01-15",
    "date_reported": "2024-01-16",
    "accident_location": "Los Angeles, CA",
    "claimed_amount": 5000.0,
    "police_report_available": true,
    "injuries_reported": false
  },
  "vision_result": {
    // <-- Paste entire VisionResult JSON from SageMaker output here
  }
}
```

**Required `claim` Fields** (`NormalizedClaimFields` schema):
- `external_claim_number`: String, your claim ID
- `accident_date`: ISO date string `"YYYY-MM-DD"`
- `date_reported`: ISO date string `"YYYY-MM-DD"`
- `accident_location`: String (city, state)
- `claimed_amount`: Float, total claim amount in USD
- `police_report_available`: Boolean
- `injuries_reported`: Boolean

**Optional `claim` Fields** (defaults applied if missing):
- `incident_time`: ISO time string (defaults to 12:00 midday)
- All other demographic fields default to modal training categories

### C3: Lambda Scoring Output

**Output from `insurance-claims-scoring-fn` Lambda** (`ScoringResult`):

```json
{
  "statusCode": 200,
  "body": {
    "schema_version": "1.0",
    "claim_id": "CLM-12345",
    "status": "success",
    "severity": {
      "score": 0.123,
      "level": "low",
      "model_version": "overlap_aware_heuristic_v1",
      "method": "heuristic",
      "confidence": 0.841
    },
    "fraud": {
      "score": 0.042,
      "model_version": "xgb_v1",
      "confidence": 0.916,
      "risk_factors": [
        "Premium level (-0.47)",
        "TENURE (-0.18)",
        "Report delay (+0.14)",
        "Visual damage mismatch with claimed severity (+0.09)",
        "Claim amount (-0.06)"
      ]
    },
    "duplicate_image_detected": null,
    "warnings": [],
    "processing_time_ms": 73
  }
}
```

**Field Definitions**:

#### Severity Object
- `score`: Float in [0, 1], overlap-aware damage proxy
  - `0.0-0.15` = LOW (minor)
  - `0.15-0.30` = MODERATE
  - `0.30-0.60` = HIGH
  - `0.60-1.0` = CRITICAL (total loss)
- `level`: Enum `"low"`, `"moderate"`, `"high"`, `"critical"`
- `confidence`: Detection confidence (max confidence from all detections)

#### Fraud Object
- `score`: Float in [0, 1], calibrated fraud probability
  - **Updated thresholds** (after v3 deployment):
    - `< 0.25` = LOW risk
    - `0.25-0.50` = MEDIUM risk
    - `≥ 0.50` = HIGH risk
- `confidence`: Model prediction confidence (1.0 - 2.0 × |0.5 - score|)
- `risk_factors`: Top-5 SHAP reason codes explaining the prediction
  - Positive values (+X) **increase** fraud probability
  - Negative values (-X) **decrease** fraud probability (protective factors)
  - **Mismatch guardrails**: If extreme visual-claimed mismatch detected:
    - `$20K+ claim + <10% visual` → score forced to `0.55` (HIGH)
    - `$8K-20K claim + <10% visual` → score forced to `0.35` (MEDIUM)
    - Top reason code: `"High/Moderate claimed amount with minimal or zero detected visual damage"`

**Risk Level Mapping for Routing**:
```python
if fraud_score < 0.25:
    routing = "AUTO_APPROVE"  # or "STANDARD_REVIEW"
elif fraud_score < 0.50:
    routing = "STANDARD_REVIEW"
else:  # fraud_score >= 0.50
    routing = "SIU_FRAUD_INVESTIGATION"
```

---

## Part D: What You Need to Build to Complete the Project

Your integration work starts **after** the ML services (SageMaker + Lambda) are deployed. Here's what remains:

### D1: API Gateway + Claim Ingestion Lambda

**Purpose**: Accept raw claim submission from frontend/policy system and normalize fields.

**Input** (from frontend):
```json
{
  "claimNumber": "CLM-12345",
  "accidentDate": "01/15/2024",
  "reportedDate": "01/16/2024",
  "location": "Los Angeles, CA",
  "claimAmount": "$5,000.00",
  "policeReport": "Yes",
  "injuries": "No",
  "imageUrl": "https://frontend.com/upload/damaged_car.jpg"
}
```

**What this Lambda must do**:
1. Download image from `imageUrl` or accept base64-encoded image
2. Upload to S3 `s3://claims-bucket/images/<claim_id>.jpg`
3. Normalize claim fields:
   - Convert date formats to ISO (`"01/15/2024"` → `"2024-01-15"`)
   - Parse currency (`"$5,000.00"` → `5000.0`)
   - Convert boolean strings (`"Yes"` → `true`)
4. Output `NormalizedClaimFields` JSON (see Part C2)
5. Trigger Step Functions execution with `{claim, s3_image_uri}`

**Tech Stack**:
- AWS Lambda (Python/Node.js)
- API Gateway REST or HTTP API
- S3 SDK for image upload

### D2: AWS Step Functions State Machine

**Purpose**: Orchestrate the complete claim adjudication workflow.

**State Machine Flow**:

```
START
  ↓
[1] Upload Image to S3
  ↓
[2] InvokeEndpointAsync (SageMaker Vision)
  ↓
[3] Poll S3 for VisionResult Output
  ↓ (loop until ready)
[4] Invoke insurance-claims-scoring-fn Lambda
  ↓
[5] Decision: If fraud_score >= 0.50 → Go to Bedrock Explanation
  ↓                            else → Go to Auto-Approve
[6a] Bedrock GenAI Explanation (for HIGH risk)
  ↓
[6b] Persist to DynamoDB + S3
  ↓
END (return routing decision)
```

**Key States**:

```json
{
  "Comment": "Insurance Claims Adjudication Workflow",
  "StartAt": "UploadImageToS3",
  "States": {
    "UploadImageToS3": {
      "Type": "Task",
      "Resource": "arn:aws:lambda:...:function:upload-image-fn",
      "Next": "InvokeSageMakerVision"
    },
    "InvokeSageMakerVision": {
      "Type": "Task",
      "Resource": "arn:aws:states:::sagemaker:invokeEndpointAsync",
      "Parameters": {
        "EndpointName": "insurance-claims-vision-...-endpoint",
        "InputLocation.$": "$.s3_image_uri",
        "ContentType": "image/jpeg"
      },
      "ResultPath": "$.sagemaker_invocation",
      "Next": "WaitForVisionResult"
    },
    "WaitForVisionResult": {
      "Type": "Wait",
      "Seconds": 3,
      "Next": "CheckVisionOutput"
    },
    "CheckVisionOutput": {
      "Type": "Task",
      "Resource": "arn:aws:lambda:...:function:check-s3-output-fn",
      "Next": "VisionResultReady?",
      "ResultPath": "$.vision_result"
    },
    "VisionResultReady?": {
      "Type": "Choice",
      "Choices": [{
        "Variable": "$.vision_result.status",
        "StringEquals": "success",
        "Next": "InvokeScoringLambda"
      }],
      "Default": "WaitForVisionResult"
    },
    "InvokeScoringLambda": {
      "Type": "Task",
      "Resource": "arn:aws:lambda:us-east-1:...:function:insurance-claims-scoring-fn",
      "Parameters": {
        "claim.$": "$.claim",
        "vision_result.$": "$.vision_result"
      },
      "ResultPath": "$.scoring_result",
      "Next": "HighFraudRisk?"
    },
    "HighFraudRisk?": {
      "Type": "Choice",
      "Choices": [{
        "Variable": "$.scoring_result.body.fraud.score",
        "NumericGreaterThanEquals": 0.50,
        "Next": "GenerateBedrockExplanation"
      }],
      "Default": "PersistToDynamoDB"
    },
    "GenerateBedrockExplanation": {
      "Type": "Task",
      "Resource": "arn:aws:lambda:...:function:bedrock-explanation-fn",
      "Next": "PersistToDynamoDB"
    },
    "PersistToDynamoDB": {
      "Type": "Task",
      "Resource": "arn:aws:lambda:...:function:persist-results-fn",
      "End": true
    }
  }
}
```

**Tech Stack**:
- AWS Step Functions (Standard workflow for async operations)
- S3 Event Notifications or polling Lambda for SageMaker output
- DynamoDB for results persistence

### D3: Amazon Bedrock GenAI Explanation Worker

**Purpose**: Generate human-readable adjuster summaries from SHAP reason codes + visual detections.

**Input** (from Step Functions):
```json
{
  "claim_id": "CLM-12345",
  "claimed_amount": 28500.0,
  "visual_detections": ["glass_shatter (96%)", "dent (88%)"],
  "visual_severity": "CRITICAL (94.2%)",
  "fraud_score": 0.055,
  "fraud_risk": "HIGH",
  "shap_reasons": [
    "High claimed amount with minimal or zero detected visual damage",
    "Report delay (+0.18)",
    "TENURE (-0.37)"
  ]
}
```

**Prompt Template** (for Bedrock Claude):
```
You are an insurance claims adjuster AI assistant. Analyze this claim and provide a concise routing recommendation.

Claim ID: {claim_id}
Claimed Amount: ${claimed_amount:,.2f}
Visual Damage Detected: {visual_detections}
Visual Severity: {visual_severity}
Fraud Risk Score: {fraud_score:.1%} ({fraud_risk})

Top Risk Factors (SHAP):
{shap_reasons_formatted}

Task: Generate a 2-3 sentence summary explaining why this claim is flagged as {fraud_risk} risk, and recommend one of:
- AUTO_APPROVE (low risk, no anomalies)
- STANDARD_REVIEW (moderate risk, needs adjuster review)
- SIU_FRAUD_INVESTIGATION (high risk, potential fraud)

Format: Professional, concise, evidence-based.
```

**Output**:
```json
{
  "summary": "This claim shows a severe visual-claimed mismatch: $28,500 claimed with zero detected visual damage. Combined with the 50-day report delay and new customer tenure, this presents a high fraud risk. Recommend immediate SIU investigation.",
  "routing_recommendation": "SIU_FRAUD_INVESTIGATION",
  "confidence": "high"
}
```

**Tech Stack**:
- AWS Lambda (Python + boto3)
- Amazon Bedrock (Claude 3.5 Sonnet or Haiku)
- LangChain or direct Bedrock API calls

### D4: Final End-to-End Integration Demo

**Deliverables**:
1. Working Step Functions state machine
2. Postman collection or curl commands for API Gateway
3. Sample claims (3-5) covering LOW/MEDIUM/HIGH fraud scenarios
4. Architecture diagram showing complete flow
5. Demo video or screenshots of:
   - Claim submission via API Gateway
   - Step Functions execution graph
   - SageMaker/Lambda invocations
   - Bedrock-generated explanations
   - DynamoDB results

**Success Criteria**:
- E2E latency < 10 seconds (SageMaker async bottleneck)
- Fraud detection accuracy validated on held-out test set
- GenAI explanations are factually grounded in SHAP reasons
- System handles failure cases gracefully (missing images, timeouts)

---

## 🆘 Troubleshooting

### Issue: Lambda Timeout (10s init timeout)

**Symptom**: `Task timed out after 10.00 seconds`

**Cause**: Model loading at module-level (cold start)

**Solution**: Already fixed in v3 (lazy loading on first invocation). If you see this:
1. Check Lambda logs: `aws logs tail /aws/lambda/insurance-claims-scoring-fn --follow`
2. Verify v3 image is deployed: `aws lambda get-function --function-name insurance-claims-scoring-fn --query 'Code.ImageUri'`

### Issue: SageMaker "Got unexpected extra argument (serve)"

**Symptom**: Health check fails immediately after endpoint creation

**Cause**: Missing bash wrapper for `serve` argument

**Solution**: Already fixed in v9 (`/start.sh` wrapper). Verify Dockerfile has:
```dockerfile
COPY docker/vision/start.sh /start.sh
RUN chmod +x /start.sh
ENTRYPOINT ["/start.sh"]
```

### Issue: Docker Build Hangs at pip install

**Symptom**: Build stuck for 10+ minutes at scipy/SHAP installation

**Cause**: pip compiling from source instead of downloading wheels

**Solution**: Already fixed in v3 (Dockerfile has `--only-binary=:all:`). Verify:
```dockerfile
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt
```

### Issue: AWS Learner Lab Credentials Expired

**Symptom**: `AccessDeniedException` with `voc-cancel-cred` policy

**Solution**:
1. Go to AWS Learner Lab console
2. Click "Start Lab" (wait for green status)
3. Update `~/.aws/credentials` with new credentials
4. Retry deployment

### Issue: ECR Push Timeout

**Symptom**: Push stalls at 400MB+ for 20+ minutes

**Cause**: Slow internet connection or Docker layer caching issue

**Solution**:
1. Switch to faster internet (mobile hotspot if campus Wi-Fi is slow)
2. Use `--no-cache` flag in docker build
3. Push during off-peak hours

---

## 📞 Support

For deployment issues:
1. Check CloudWatch Logs for Lambda/SageMaker errors
2. Review this guide's troubleshooting section
3. Run `pytest tests/unit/ -v` to verify local environment
4. Consult AWS documentation for service-specific issues

---

**Good luck with the integration, Malak! 🚀**

**Last Updated**: December 2026  
**Compatible with**: Lambda v3, SageMaker Vision v9
