from datetime import date

from src.documents.queries import CLAIM_QUERIES


def build_synthetic_textract_response(claim):
    blocks = []

    for field_name, value in claim.fields.model_dump().items():
        query_id = f"query-{field_name}"
        answer_id = f"answer-{field_name}"

        query = {
            "BlockType": "QUERY",
            "Id": query_id,
            "Page": 1,
            "Query": {
                "Text": CLAIM_QUERIES[field_name],
                "Alias": field_name,
            },
        }

        if value is not None:
            if isinstance(value, bool):
                text = "Yes" if value else "No"

            elif isinstance(value, date):
                text = value.strftime("%d/%m/%Y")

            elif isinstance(value, float):
                text = f"{value:,.2f}"

            else:
                text = str(value)

            query["Relationships"] = [
                {
                    "Type": "ANSWER",
                    "Ids": [answer_id],
                }
            ]

            blocks.append(
                {
                    "BlockType": "QUERY_RESULT",
                    "Id": answer_id,
                    "Text": text,
                    "Confidence": 98.0,
                    "Page": 1,
                }
            )

        blocks.append(query)

    return {
        "JobStatus": "SUCCEEDED",
        "DocumentMetadata": {"Pages": 1},
        "Blocks": blocks,
    }
