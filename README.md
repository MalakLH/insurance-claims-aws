# Multimodal Auto Insurance Claims Triage & Fraud Detection Pipeline

A production-ready AI/ML system for automated insurance claims processing that combines computer vision-based vehicle damage detection with multimodal fraud scoring and SHAP explainability.

## 🎯 Overview

This system automatically triages auto insurance claims by:

1. **Visual Damage Detection**: YOLOv11n model identifies and localizes 6 types of vehicle damage from claim photos
2. **Overlap-Aware Severity Scoring**: Computes damage severity proxy (0-100%) accounting for detection overlap
3. **Multimodal Fraud Detection**: XGBoost classifier with visual-claimed mismatch features and SHAP explanations
4. **Automated Routing**: LOW/MEDIUM/HIGH risk classification for claim adjudication workflow

**Key Results**:
- Vision: 70.4% mAP50 on CarDD dataset, 84-96% confidence on real claims
- Fraud: Multimodal guardrails detect extreme visual-claimed mismatches (e.g., $20K+ claim with 0% visual damage → 55% fraud)
- Latency: 250ms Lambda scoring (warm), 1.3s SageMaker async inference
- Cost: ~$0.015 per E2E claim (SageMaker + Lambda)

---

## 🏗️ Architecture & Tech Stack

### Vision Service (SageMaker Async Inference)
- **Model**: YOLOv11n (640px, CPU-optimized) trained on CarDD dataset
- **Deployment**: Custom BYOC Docker container (`docker/vision/`) on Amazon SageMaker Asynchronous Inference
- **Instance**: `ml.m5.large` (2 vCPU, 8 GB RAM)
- **Performance**: ~108ms model inference, ~1.3s E2E async invocation
- **Cost**: ~$0.012 per claim (billed per second, teardown when idle)

### Scoring Service (AWS Lambda Container)
- **Models**: 
  - Overlap-aware visual severity estimator (heuristic)
  - Calibrated XGBoost fraud classifier + SHAP TreeExplainer
- **Deployment**: Serverless container (`docker/scoring/`) with lazy model loading
- **Configuration**: 1024 MB memory, 60s timeout
- **Performance**: ~70ms scoring (warm), ~250ms E2E Lambda latency
- **Cost**: $0 idle, ~$0.0000002 per invocation

### Orchestration & GenAI Layer (Next Phase)
- **Planned**: AWS Step Functions + Amazon Bedrock + DynamoDB/S3
- **Goal**: End-to-end claim adjudication with LLM-generated explanations

---

## 📁 Repository Structure

```
insurance-claims-aws/
├── src/
│   ├── contracts/           # Pydantic schemas (VisionResult, ScoringResult, etc.)
│   ├── vision/              # YOLOv11n inference module + SageMaker serve.py
│   ├── scoring/             # Fraud + severity scoring + Lambda handler
│   └── ...
├── docker/
│   ├── vision/              # SageMaker BYOC Dockerfile (libgl1 + bash wrapper)
│   └── scoring/             # Lambda container Dockerfile (--only-binary=:all:)
├── scripts/
│   ├── deploy_vision_sagemaker.py         # Deploy vision endpoint
│   ├── cleanup_vision_sagemaker.py        # Teardown vision endpoint
│   ├── deploy_scoring_lambda.py           # Deploy scoring Lambda
│   ├── cleanup_scoring_lambda.py          # Remove scoring Lambda
│   ├── manual_aws_visual_e2e.py           # E2E test with visual output
│   └── batch_lambda_comparison.py         # Batch benchmark on 6 test cases
├── tests/
│   └── unit/                # 60+ unit tests (pytest)
├── docs/
│   ├── LEARNER_LAB_SETUP.md              # AWS Learner Lab configuration
│   └── MALAK_AWS_DEPLOYMENT_AND_INTEGRATION.md  # Step-by-step deployment guide
├── artifacts/
│   ├── yolo_cardd_v1/weights/best.pt     # Trained YOLOv11n weights
│   └── fraud_xgb_v1/                      # Trained XGBoost pipeline + metadata
├── Dataset/CarDD_release/CarDD_COCO/      # Training data (not tracked)
└── outputs/batch_comparison/              # Sample annotated images (not tracked)
```

---

## 🚀 Quickstart (Local Development)

### Prerequisites
- Python 3.11+
- Docker Desktop (with buildx for multi-platform builds)
- AWS CLI configured with Learner Lab credentials (for deployment)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests

```bash
pytest tests/unit/ -v
# Expected: 60 passed, 1 skipped (smoke test)
```

### 3. Local Vision Inference (CPU-only)

```python
from src.vision.detector import DamageDetector

detector = DamageDetector("artifacts/yolo_cardd_v1/weights/best.pt")
result = detector.detect(
    claim_id="TEST-001",
    image_sources=["path/to/damaged_car.jpg"]
)

print(f"Detected {len(result.images[0].detections)} damages")
for det in result.images[0].detections:
    print(f"  {det.damage_type}: {det.confidence:.2%}")
```

### 4. Local Fraud Scoring

```python
from src.contracts.document import NormalizedClaimFields
from src.contracts.vision import VisionResult
from src.scoring import service

# ... (prepare normalized_fields and vision_result) ...

scoring_result = service.score_claim(
    normalized_fields=normalized_fields,
    vision_result=vision_result,
    claim_id="TEST-001"
)

print(f"Fraud score: {scoring_result.fraud.score:.1%}")
print(f"Top reason: {scoring_result.fraud.risk_factors[0]}")
```

### 5. Run E2E Visual Validation (AWS)

Requires deployed SageMaker + Lambda (see [Malak's Deployment Guide](docs/MALAK_AWS_DEPLOYMENT_AND_INTEGRATION.md)):

```bash
python scripts/manual_aws_visual_e2e.py
# Outputs annotated image to outputs/e2e_aws_result.jpg
```

---

## 📊 Model Performance

### Vision (YOLOv11n on CarDD)
| Metric | Value |
|--------|-------|
| mAP50 (test) | 70.4% |
| Precision | 0.729 |
| Recall | 0.682 |
| Inference (640px) | 108ms (CPU) |

**Damage Types**: dent, scratch, crack, glass_shatter, lamp_broken, tire_flat

### Fraud Detection (XGBoost + Mismatch Guardrails)
| Metric | Value |
|--------|-------|
| PR-AUC (validation) | 0.185 (synthetic labels) |
| Discrimination Range | 4%-55% fraud probability |
| Mismatch Guardrail | $20K+ claim + <10% visual → 55% fraud |
| SHAP Explainability | Top-5 reason codes per prediction |

**Risk Thresholds**: LOW < 25%, MEDIUM 25-50%, HIGH ≥ 50%

---

## 🌐 AWS Deployment

**For step-by-step deployment instructions**, see:
- **[docs/MALAK_AWS_DEPLOYMENT_AND_INTEGRATION.md](docs/MALAK_AWS_DEPLOYMENT_AND_INTEGRATION.md)** - Complete deployment guide with CLI commands and AWS Console walkthrough

**Quick Deploy** (requires AWS credentials):

```bash
# 1. Deploy Scoring Lambda (serverless, $0 idle)
python scripts/deploy_scoring_lambda.py

# 2. Deploy Vision Endpoint (on-demand, teardown when idle)
python scripts/deploy_vision_sagemaker.py

# 3. Run E2E test
python scripts/manual_aws_visual_e2e.py

# 4. Teardown Vision Endpoint (Lambda stays)
python scripts/cleanup_vision_sagemaker.py
```

---

## 🧪 Testing

```bash
# Unit tests
pytest tests/unit/ -v

# E2E test with live AWS Lambda (no SageMaker)
python scripts/batch_lambda_comparison.py

# Full E2E with SageMaker + Lambda
python scripts/manual_aws_visual_e2e.py
```

---

## 📝 Input/Output Contracts

### Vision Service Input
```json
{
  "claim_id": "CLM-12345",
  "image_sources": ["s3://bucket/key.jpg"]
}
```

### Vision Service Output (`VisionResult`)
```json
{
  "claim_id": "CLM-12345",
  "status": "success",
  "model_version": "yolo_cardd_v1",
  "images": [{
    "image": {"bucket": "...", "key": "..."},
    "status": "success",
    "detections": [{
      "damage_type": "dent",
      "confidence": 0.85,
      "bounding_box": {"x_min": 0.3, "y_min": 0.4, "x_max": 0.5, "y_max": 0.6}
    }]
  }]
}
```

### Scoring Service Input
```json
{
  "claim": {
    "external_claim_number": "CLM-12345",
    "accident_date": "2024-01-15",
    "date_reported": "2024-01-16",
    "claimed_amount": 5000.0,
    "police_report_available": true,
    "injuries_reported": false
  },
  "vision_result": { /* VisionResult from above */ }
}
```

### Scoring Service Output (`ScoringResult`)
```json
{
  "status": "success",
  "claim_id": "CLM-12345",
  "severity": {
    "score": 0.123,
    "level": "low",
    "confidence": 0.85
  },
  "fraud": {
    "score": 0.056,
    "confidence": 0.89,
    "risk_factors": [
      "Premium level (-0.47)",
      "Report delay (+0.14)",
      "Visual damage mismatch with claimed severity (+0.09)"
    ]
  },
  "processing_time_ms": 73
}
```

---

## 🔮 Next Steps (For Malak)

To complete the end-to-end claims processing pipeline:

1. **API Gateway + Claim Ingestion Lambda**: Accept raw claim JSON + image upload, normalize fields
2. **AWS Step Functions State Machine**: Orchestrate S3 → SageMaker → Lambda → Bedrock → DynamoDB
3. **Amazon Bedrock GenAI Explanation Worker**: Generate human-readable adjuster summaries from SHAP reason codes
4. **Final Integration Demo**: Complete E2E from claim submission to routing decision

See [docs/MALAK_AWS_DEPLOYMENT_AND_INTEGRATION.md](docs/MALAK_AWS_DEPLOYMENT_AND_INTEGRATION.md) for detailed integration guidance.

---

## 📄 License

MIT License - See LICENSE file for details

---

## 👥 Contributors

- **Eya Abidi** - ML Infrastructure & AWS Deployment
- **Malak** - GenAI Integration & Orchestration (Next Phase)

---

## 🙏 Acknowledgments

- CarDD Dataset: Wang et al., "CarDD: A New Dataset for Vision-based Car Damage Detection"
- YOLOv11: Ultralytics
- AWS Learner Lab: Amazon Web Services Education

---

**Last Updated**: December 2026  
**Production Status**: ✅ Vision + Scoring Services Deployed (Lambda v3)
