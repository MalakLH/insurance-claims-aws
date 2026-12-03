import pytest
from botocore.loaders import Loader
from botocore.model import ServiceModel
from botocore.validate import validate_parameters

from src.documents.queries import build_analysis_options

pytestmark = pytest.mark.integration


def test_textract_async_request_schema():
    loader = Loader()

    service_description = loader.load_service_model(
        "textract",
        "service-2",
    )

    service_model = ServiceModel(
        service_description,
        service_name="textract",
    )

    operation = service_model.operation_model("StartDocumentAnalysis")

    request = {
        "DocumentLocation": {
            "S3Object": {
                "Bucket": "insurance-test-bucket",
                "Name": "claims/test/claim.pdf",
            }
        },
        **build_analysis_options(),
    }

    validate_parameters(
        request,
        operation.input_shape,
    )
