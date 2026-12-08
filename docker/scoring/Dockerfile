# AWS Lambda Container for Fraud & Severity Scoring
# Base: AWS official Lambda Python 3.11 (native Docker v2 schema 2 manifests)

FROM public.ecr.aws/lambda/python:3.11

# Copy requirements file
COPY docker/scoring/requirements.txt ${LAMBDA_TASK_ROOT}/

# Install dependencies using ONLY pre-built binary wheels (no compilation)
# This ensures fast builds (<60s) by avoiding scipy/SHAP source compilation
RUN pip install --no-cache-dir --only-binary=:all: --upgrade pip && \
    pip install --no-cache-dir --only-binary=:all: -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Copy source code modules
COPY src/contracts/ ${LAMBDA_TASK_ROOT}/src/contracts/
COPY src/core/ ${LAMBDA_TASK_ROOT}/src/core/
COPY src/scoring/ ${LAMBDA_TASK_ROOT}/src/scoring/

# Copy trained model artifacts
COPY artifacts/fraud_xgb_v1/ ${LAMBDA_TASK_ROOT}/artifacts/fraud_xgb_v1/

# Create __init__.py files for Python module resolution
RUN touch ${LAMBDA_TASK_ROOT}/src/__init__.py \
    ${LAMBDA_TASK_ROOT}/src/contracts/__init__.py \
    ${LAMBDA_TASK_ROOT}/src/core/__init__.py \
    ${LAMBDA_TASK_ROOT}/src/scoring/__init__.py

# Set environment variable for artifacts directory
ENV ARTIFACTS_DIR=/var/task/artifacts/fraud_xgb_v1

# Set Lambda handler (module.function format)
CMD ["src.scoring.lambda_handler.handler"]
