import pytest

from src.contracts.document import NormalizedClaimFields
from src.normalization.field_mapping import (
    FORM_FIELD_MAPPING,
    normalize_label,
    resolve_field_name,
)


def test_mapping_covers_all_contract_fields():
    assert set(FORM_FIELD_MAPPING.values()) == set(NormalizedClaimFields.model_fields)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Policy Number", "policy_number"),
        ("POLICY NUMBER", "policy_number"),
        ("  Policy Number: ", "policy_number"),
        ("Policy No.", "policy_number"),
        ("Date of Loss", "accident_date"),
        ("Vehicle Colour", "vehicle_color"),
        ("Amount Claimed", "claimed_amount"),
        ("policy_number", "policy_number"),
        ("Unknown Label", None),
        ("", None),
    ],
)
def test_resolve_field_name(label, expected):
    assert resolve_field_name(label) == expected


def test_normalize_label():
    assert normalize_label("  POLICY   NUMBER: ") == "policy number"
