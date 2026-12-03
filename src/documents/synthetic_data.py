import random
from datetime import date, timedelta
from typing import Literal

from pydantic import Field

from src.contracts.claim import ClaimId
from src.contracts.common import ContractModel
from src.contracts.document import NormalizedClaimFields

ClaimScenario = Literal[
    "complete",
    "incomplete",
    "inconsistent",
]

REFERENCE_DATE = date(2026, 11, 30)

FIRST_NAMES = [
    "Alex",
    "Jordan",
    "Taylor",
    "Morgan",
    "Casey",
    "Jamie",
    "Daniel",
    "Emma",
    "Sarah",
    "Lucas",
]

LAST_NAMES = [
    "Smith",
    "Martin",
    "Wilson",
    "Brown",
    "Clark",
    "Anderson",
    "Thomas",
    "Robert",
    "Bernard",
    "Miller",
]

VEHICLES = [
    ("Toyota", "Corolla"),
    ("Volkswagen", "Golf"),
    ("Renault", "Clio"),
    ("Hyundai", "Tucson"),
    ("Peugeot", "208"),
    ("Ford", "Focus"),
    ("Audi", "A3"),
    ("BMW", "320i"),
    ("Kia", "Sportage"),
    ("Mercedes-Benz", "A-Class"),
]

VEHICLE_COLORS = [
    "White",
    "Black",
    "Silver",
    "Grey",
    "Blue",
    "Red",
]

LOCATIONS = [
    "Main Street",
    "Central Avenue",
    "North Road",
    "Westside Parking Lot",
    "Oak Street",
    "Highway A1",
    "City Centre",
    "Residential Parking Area",
]

REMOVABLE_FIELDS = [
    "policy_number",
    "accident_location",
    "accident_description",
    "date_reported",
    "registration_number",
    "vehicle_year",
    "claimed_amount",
    "police_report_available",
    "witness_available",
]


class AccidentProfile(ContractModel):
    cause: str
    descriptions: list[str]
    min_amount: int
    max_amount: int
    police_report_probability: float
    witness_probability: float
    injury_probability: float


ACCIDENT_PROFILES = [
    AccidentProfile(
        cause="Rear-end collision",
        descriptions=[
            "The insured vehicle was struck from behind "
            "while stopped at a traffic light. Damage was "
            "reported to the rear bumper and tail lights.",
            "A following vehicle failed to stop in time, "
            "causing damage to the rear of the insured car.",
        ],
        min_amount=800,
        max_amount=8000,
        police_report_probability=0.75,
        witness_probability=0.60,
        injury_probability=0.15,
    ),
    AccidentProfile(
        cause="Side impact collision",
        descriptions=[
            "Another vehicle collided with the driver's "
            "side at an intersection, damaging the doors "
            "and side panels.",
            "The insured vehicle sustained lateral damage "
            "following a collision at a road junction.",
        ],
        min_amount=1500,
        max_amount=12000,
        police_report_probability=0.85,
        witness_probability=0.65,
        injury_probability=0.25,
    ),
    AccidentProfile(
        cause="Parking accident",
        descriptions=[
            "The vehicle was found with scratches and "
            "dents on the passenger door after being "
            "parked in a public parking area.",
            "A low-speed parking manoeuvre resulted in damage to the front bumper.",
        ],
        min_amount=200,
        max_amount=2500,
        police_report_probability=0.20,
        witness_probability=0.15,
        injury_probability=0.0,
    ),
    AccidentProfile(
        cause="Hail damage",
        descriptions=[
            "A hailstorm caused multiple dents to the vehicle roof and bonnet.",
            "The insured vehicle was exposed to severe "
            "hail, resulting in body panel damage and "
            "cracks in the windshield.",
        ],
        min_amount=500,
        max_amount=6000,
        police_report_probability=0.05,
        witness_probability=0.20,
        injury_probability=0.0,
    ),
    AccidentProfile(
        cause="Windshield damage",
        descriptions=[
            "A stone projected from another vehicle "
            "struck the windshield, causing a visible crack.",
            "Falling debris damaged the front windshield "
            "while the insured vehicle was parked.",
        ],
        min_amount=150,
        max_amount=1500,
        police_report_probability=0.05,
        witness_probability=0.10,
        injury_probability=0.0,
    ),
    AccidentProfile(
        cause="Vandalism",
        descriptions=[
            "The insured vehicle was deliberately scratched while parked overnight.",
            "The claimant discovered a broken side window "
            "and damage to the exterior body panels.",
        ],
        min_amount=300,
        max_amount=4000,
        police_report_probability=0.80,
        witness_probability=0.10,
        injury_probability=0.0,
    ),
]


class SyntheticClaim(ContractModel):
    claim_id: ClaimId
    scenario: ClaimScenario

    fields: NormalizedClaimFields

    intentionally_missing_fields: list[str] = Field(default_factory=list)

    intentional_inconsistencies: list[str] = Field(default_factory=list)


def generate_claim(
    index: int,
    seed: int = 42,
    scenario: ClaimScenario = "complete",
) -> SyntheticClaim:
    if index < 1:
        raise ValueError("Claim index must be positive")

    if scenario not in (
        "complete",
        "incomplete",
        "inconsistent",
    ):
        raise ValueError("Unsupported claim scenario")

    rng = random.Random(f"{seed}:{index}")

    vehicle_make, vehicle_model = rng.choice(VEHICLES)
    profile = rng.choice(ACCIDENT_PROFILES)

    accident_date = REFERENCE_DATE - timedelta(days=rng.randint(15, 180))

    date_reported = accident_date + timedelta(days=rng.randint(0, 14))

    vehicle_year = rng.randint(
        2010,
        accident_date.year,
    )

    fields = NormalizedClaimFields(
        external_claim_number=f"EXT-2026-{index:05d}",
        policy_number=f"MOT-2026-{index:05d}",
        claimant_name=(f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"),
        accident_date=accident_date,
        date_reported=date_reported,
        accident_location=rng.choice(LOCATIONS),
        accident_description=rng.choice(profile.descriptions),
        cause_of_loss=profile.cause,
        vehicle_make=vehicle_make,
        vehicle_model=vehicle_model,
        vehicle_year=vehicle_year,
        vehicle_color=rng.choice(VEHICLE_COLORS),
        registration_number=f"TEST-{index:05d}",
        claimed_amount=float(
            rng.randint(
                profile.min_amount,
                profile.max_amount,
            )
        ),
        currency="EUR",
        police_report_available=(rng.random() < profile.police_report_probability),
        witness_available=(rng.random() < profile.witness_probability),
        injuries_reported=(rng.random() < profile.injury_probability),
    )

    missing_fields: list[str] = []
    inconsistencies: list[str] = []

    if scenario == "incomplete":
        missing_fields = rng.sample(
            REMOVABLE_FIELDS,
            k=rng.randint(1, 3),
        )

        for field_name in missing_fields:
            setattr(fields, field_name, None)

    elif scenario == "inconsistent":
        fields.date_reported = accident_date - timedelta(days=rng.randint(1, 7))

        inconsistencies.append("REPORTING_DATE_BEFORE_ACCIDENT")

    return SyntheticClaim(
        claim_id=f"CLM-{index:05d}",
        scenario=scenario,
        fields=fields,
        intentionally_missing_fields=missing_fields,
        intentional_inconsistencies=inconsistencies,
    )


def generate_dataset(
    count: int = 20,
    seed: int = 42,
    incomplete_ratio: float = 0.25,
    inconsistent_ratio: float = 0.10,
) -> list[SyntheticClaim]:
    if count < 1:
        raise ValueError("Dataset count must be positive")

    if not 0 <= incomplete_ratio <= 1:
        raise ValueError("Incomplete ratio must be between 0 and 1")

    if not 0 <= inconsistent_ratio <= 1:
        raise ValueError("Inconsistent ratio must be between 0 and 1")

    if incomplete_ratio + inconsistent_ratio > 1:
        raise ValueError("Combined scenario ratios cannot exceed 1")

    incomplete_count = round(count * incomplete_ratio)

    inconsistent_count = min(
        round(count * inconsistent_ratio),
        count - incomplete_count,
    )

    rng = random.Random(seed)

    indices = list(range(1, count + 1))
    rng.shuffle(indices)

    incomplete_indices = set(indices[:incomplete_count])

    inconsistent_indices = set(
        indices[incomplete_count : incomplete_count + inconsistent_count]
    )

    claims = []

    for index in range(1, count + 1):
        scenario: ClaimScenario = "complete"

        if index in incomplete_indices:
            scenario = "incomplete"

        elif index in inconsistent_indices:
            scenario = "inconsistent"

        claims.append(
            generate_claim(
                index=index,
                seed=seed,
                scenario=scenario,
            )
        )

    return claims
