import re

from src.contracts.document import NormalizedClaimFields
from src.documents.queries import (
    CLAIM_QUERIES,
    MAX_ASYNC_QUERIES_PER_PAGE,
    build_analysis_options,
    build_queries_config,
)


def test_all_contract_fields_have_queries():
    assert set(CLAIM_QUERIES) == set(NormalizedClaimFields.model_fields)


def test_query_count():
    assert len(CLAIM_QUERIES) == 18


def test_queries_respect_async_limit():
    assert len(CLAIM_QUERIES) <= MAX_ASYNC_QUERIES_PER_PAGE


def test_queries_are_not_empty():
    assert all(question.strip() for question in CLAIM_QUERIES.values())


def test_queries_are_unique():
    questions = list(CLAIM_QUERIES.values())

    assert len(questions) == len(set(questions))


def test_query_lengths():
    for alias, question in CLAIM_QUERIES.items():
        assert 1 <= len(alias) <= 200
        assert 1 <= len(question) <= 200


def test_query_alias_format():
    for alias in CLAIM_QUERIES:
        assert re.fullmatch(
            r"[a-z][a-z0-9_]*",
            alias,
        )


def test_build_queries_config():
    config = build_queries_config()

    assert "Queries" in config
    assert len(config["Queries"]) == 18


def test_query_configuration_mapping():
    config = build_queries_config()

    for query in config["Queries"]:
        alias = query["Alias"]

        assert alias in CLAIM_QUERIES
        assert query["Text"] == CLAIM_QUERIES[alias]


def test_queries_target_first_page():
    config = build_queries_config()

    for query in config["Queries"]:
        assert query["Pages"] == ["1"]


def test_query_configuration_is_independent():
    first = build_queries_config()
    second = build_queries_config()

    first["Queries"][0]["Text"] = "Modified"

    assert first != second


def test_analysis_feature_types():
    options = build_analysis_options()

    assert options["FeatureTypes"] == [
        "FORMS",
        "QUERIES",
    ]


def test_analysis_options_include_queries():
    options = build_analysis_options()

    assert options["QueriesConfig"] == build_queries_config()
