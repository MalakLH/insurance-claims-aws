from collections import Counter

import pytest

from src.documents.synthetic_data import (
    ACCIDENT_PROFILES,
    REFERENCE_DATE,
    VEHICLES,
    SyntheticClaim,
    generate_claim,
    generate_dataset,
)


def test_complete_claim_contains_all_fields():
    claim = generate_claim(index=1)

    assert claim.scenario == "complete"

    assert all(
        value is not None
        for value in claim.fields.model_dump().values()
    )

    assert claim.intentionally_missing_fields == []
    assert claim.intentional_inconsistencies == []


def test_claim_identifier():
    claim = generate_claim(index=5)

    assert claim.claim_id == "CLM-00005"


def test_claim_generation_is_reproducible():
    first = generate_claim(index=1, seed=42)
    second = generate_claim(index=1, seed=42)

    assert first == second


def test_different_seeds_generate_different_claims():
    first = generate_claim(index=1, seed=42)
    second = generate_claim(index=1, seed=100)

    assert first.fields != second.fields


def test_valid_vehicle_combination():
    for claim in generate_dataset(count=100):
        vehicle = (
            claim.fields.vehicle_make,
            claim.fields.vehicle_model,
        )

        assert vehicle in VEHICLES


def test_complete_claim_dates_are_consistent():
    claims = generate_dataset(
        count=100,
        incomplete_ratio=0,
        inconsistent_ratio=0,
    )

    for claim in claims:
        fields = claim.fields

        assert fields.accident_date <= fields.date_reported
        assert fields.date_reported <= REFERENCE_DATE

        assert (
            fields.vehicle_year
            <= fields.accident_date.year
        )


def test_accident_description_matches_cause():
    profiles = {
        profile.cause: profile
        for profile in ACCIDENT_PROFILES
    }

    claims = generate_dataset(
        count=100,
        incomplete_ratio=0,
        inconsistent_ratio=0,
    )

    for claim in claims:
        profile = profiles[claim.fields.cause_of_loss]

        assert (
            claim.fields.accident_description
            in profile.descriptions
        )


def test_claimed_amount_matches_accident_profile():
    profiles = {
        profile.cause: profile
        for profile in ACCIDENT_PROFILES
    }

    claims = generate_dataset(
        count=100,
        incomplete_ratio=0,
        inconsistent_ratio=0,
    )

    for claim in claims:
        profile = profiles[claim.fields.cause_of_loss]

        assert (
            profile.min_amount
            <= claim.fields.claimed_amount
            <= profile.max_amount
        )


def test_incomplete_claim_has_missing_fields():
    claim = generate_claim(
        index=1,
        scenario="incomplete",
    )

    assert 1 <= len(
        claim.intentionally_missing_fields
    ) <= 3

    actual_missing = {
        key
        for key, value
        in claim.fields.model_dump().items()
        if value is None
    }

    assert actual_missing == set(
        claim.intentionally_missing_fields
    )


def test_inconsistent_claim_has_invalid_reporting_date():
    claim = generate_claim(
        index=1,
        scenario="inconsistent",
    )

    assert (
        claim.fields.date_reported
        < claim.fields.accident_date
    )

    assert (
        "REPORTING_DATE_BEFORE_ACCIDENT"
        in claim.intentional_inconsistencies
    )


def test_dataset_size():
    claims = generate_dataset(count=20)

    assert len(claims) == 20


def test_dataset_claim_ids_are_unique():
    claims = generate_dataset(count=100)

    ids = {claim.claim_id for claim in claims}

    assert len(ids) == 100


def test_dataset_scenario_distribution():
    claims = generate_dataset(
        count=20,
        incomplete_ratio=0.25,
        inconsistent_ratio=0.10,
    )

    counts = Counter(
        claim.scenario for claim in claims
    )

    assert counts["complete"] == 13
    assert counts["incomplete"] == 5
    assert counts["inconsistent"] == 2


def test_dataset_is_reproducible():
    assert generate_dataset(
        count=20,
        seed=42,
    ) == generate_dataset(
        count=20,
        seed=42,
    )


def test_dataset_can_contain_only_complete_claims():
    claims = generate_dataset(
        count=10,
        incomplete_ratio=0,
        inconsistent_ratio=0,
    )

    assert all(
        claim.scenario == "complete"
        for claim in claims
    )


def test_dataset_can_contain_only_incomplete_claims():
    claims = generate_dataset(
        count=10,
        incomplete_ratio=1,
        inconsistent_ratio=0,
    )

    assert all(
        claim.scenario == "incomplete"
        for claim in claims
    )


def test_dataset_can_contain_only_inconsistent_claims():
    claims = generate_dataset(
        count=10,
        incomplete_ratio=0,
        inconsistent_ratio=1,
    )

    assert all(
        claim.scenario == "inconsistent"
        for claim in claims
    )


@pytest.mark.parametrize("index", [0, -1, -10])
def test_invalid_claim_index(index):
    with pytest.raises(ValueError):
        generate_claim(index=index)


def test_invalid_scenario():
    with pytest.raises(ValueError):
        generate_claim(
            index=1,
            scenario="invalid",
        )


@pytest.mark.parametrize("count", [0, -1])
def test_invalid_dataset_count(count):
    with pytest.raises(ValueError):
        generate_dataset(count=count)


@pytest.mark.parametrize("ratio", [-0.1, 1.1])
def test_invalid_incomplete_ratio(ratio):
    with pytest.raises(ValueError):
        generate_dataset(
            incomplete_ratio=ratio,
        )


@pytest.mark.parametrize("ratio", [-0.1, 1.1])
def test_invalid_inconsistent_ratio(ratio):
    with pytest.raises(ValueError):
        generate_dataset(
            inconsistent_ratio=ratio,
        )


def test_invalid_combined_ratios():
    with pytest.raises(ValueError):
        generate_dataset(
            incomplete_ratio=0.8,
            inconsistent_ratio=0.5,
        )


@pytest.mark.parametrize(
    "scenario",
    ["complete", "incomplete", "inconsistent"],
)
def test_synthetic_claim_json_roundtrip(scenario):
    claim = generate_claim(
        index=1,
        scenario=scenario,
    )

    restored = SyntheticClaim.model_validate_json(
        claim.model_dump_json()
    )

    assert restored == claim