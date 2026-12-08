from urllib.request import Request, urlopen

from src.submission.schemas import PresignedUpload, UploadedFile

UPLOAD_TIMEOUT_SECONDS = 60


def upload_file(
    instructions: PresignedUpload,
    data: bytes,
) -> UploadedFile:
    if len(data) != instructions.size_bytes:
        raise ValueError("File size does not match upload instructions")

    request = Request(
        url=instructions.url,
        data=data,
        headers=instructions.headers,
        method=instructions.method,
    )

    with urlopen(
        request,
        timeout=UPLOAD_TIMEOUT_SECONDS,
    ) as response:
        if response.status != 200:
            raise RuntimeError("S3 upload failed")

        version_id = response.headers.get("x-amz-version-id")

    if not version_id or version_id == "null":
        raise RuntimeError("S3 did not return an object version")

    return UploadedFile(
        key=instructions.key,
        version_id=version_id,
    )
