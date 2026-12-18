import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

import app


def forty_word_summary() -> str:
    return " ".join(f"word{i}" for i in range(40))


def valid_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "paper_id": "P0001",
                "title": "A study",
                "year": 2024,
                "venue": "Journal",
                "abstract": "An abstract.",
            }
        ]
    )


def test_parse_taxonomy_deduplicates_and_always_adds_other():
    assert app.parse_taxonomy("Machine Learning, Machine Learning, Robotics") == [
        "Machine Learning",
        "Robotics",
        "Other",
    ]


def test_parse_taxonomy_preserves_existing_other():
    assert app.parse_taxonomy("Other, Robotics") == ["Other", "Robotics"]


def test_validate_dataframe_accepts_valid_csv():
    assert app.validate_dataframe(valid_dataframe()) == []


def test_validate_dataframe_rejects_empty_csv():
    errors = app.validate_dataframe(pd.DataFrame())
    assert "The uploaded CSV is empty." in errors
    assert "Missing required columns" in errors[0] or "Missing required columns" in errors[1]


def test_validate_dataframe_reports_missing_columns():
    df = valid_dataframe().drop(columns=["abstract"])
    assert app.validate_dataframe(df) == [
        "Missing required columns: abstract"
    ]


def test_validate_dataframe_reports_empty_required_column():
    df = valid_dataframe()
    df.loc[0, "title"] = "   "
    assert "These required columns contain no values: title" in app.validate_dataframe(df)


def test_validate_dataframe_reports_duplicate_paper_ids():
    df = pd.concat([valid_dataframe(), valid_dataframe()], ignore_index=True)
    assert "paper_id values must be unique." in app.validate_dataframe(df)


def test_validate_dataframe_reports_non_numeric_year():
    df = valid_dataframe()
    df.loc[0, "year"] = "not-a-year"
    assert "year must contain numeric values." in app.validate_dataframe(df)


def test_extract_json_array_accepts_markdown_fenced_json():
    content = '```json\n[{"paper_id": "P0001"}]\n```'
    assert app.extract_json_array(content) == [{"paper_id": "P0001"}]


def test_extract_json_array_rejects_non_array_json():
    with pytest.raises(ValueError, match="not a JSON array"):
        app.extract_json_array('{"paper_id": "P0001"}')


def test_validate_ai_rows_accepts_exactly_40_words():
    rows = [
        {
            "paper_id": "P0001",
            "tags": ["Machine Learning"],
            "summary": forty_word_summary(),
        }
    ]
    assert app.validate_ai_rows(rows, ["P0001"], ["Machine Learning"]) == rows


@pytest.mark.parametrize(
    ("rows", "taxonomy", "message"),
    [
        (
            [
                {
                    "paper_id": "P0001",
                    "tags": ["Machine Learning"],
                    "summary": "too short",
                }
            ],
            ["Machine Learning"],
            "exactly 40 words",
        ),
        (
            [
                {
                    "paper_id": "P0001",
                    "tags": ["Unknown"],
                    "summary": forty_word_summary(),
                }
            ],
            ["Machine Learning"],
            "belong to the taxonomy",
        ),
        (
            [
                {
                    "paper_id": "P0001",
                    "tags": ["Machine Learning", "Machine Learning"],
                    "summary": forty_word_summary(),
                }
            ],
            ["Machine Learning"],
            "unique",
        ),
    ],
)
def test_validate_ai_rows_rejects_invalid_output(rows, taxonomy, message):
    with pytest.raises(ValueError, match=message):
        app.validate_ai_rows(rows, ["P0001"], taxonomy)


def test_call_groq_returns_final_content(monkeypatch):
    create = Mock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='[{"paper_id": "P0001"}]')
                )
            ]
        )
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    content = app.call_groq(client, "prompt", max_tokens=123)

    assert content == '[{"paper_id": "P0001"}]'
    create.assert_called_once_with(
        model=app.MODEL_NAME,
        messages=[{"role": "user", "content": "prompt"}],
        temperature=0.2,
        max_tokens=123,
        reasoning_effort="low",
        reasoning_format="hidden",
    )


def test_call_groq_rejects_empty_content():
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        choices=[
                            SimpleNamespace(message=SimpleNamespace(content=""))
                        ]
                    )
                )
            )
        )
    )

    with pytest.raises(ValueError, match="empty response"):
        app.call_groq(client, "prompt", max_tokens=123)


def test_classify_and_summarize_retries_invalid_output(monkeypatch):
    invalid = json.dumps(
        [
            {
                "paper_id": "P0001",
                "tags": ["Machine Learning"],
                "summary": "too short",
            }
        ]
    )
    valid = json.dumps(
        [
            {
                "paper_id": "P0001",
                "tags": ["Machine Learning"],
                "summary": forty_word_summary(),
            }
        ]
    )
    responses = iter([invalid, valid])
    call_groq = Mock(side_effect=lambda *args, **kwargs: next(responses))

    monkeypatch.setattr(app, "load_prompt", lambda name: "{taxonomy}\n{rows_json}")
    monkeypatch.setattr(app, "call_groq", call_groq)

    result = app.classify_and_summarize(
        valid_dataframe(), ["Machine Learning"], client=Mock()
    )

    assert call_groq.call_count == 2
    assert result.loc[0, "tags"] == ["Machine Learning"]
    assert result.loc[0, "summary"] == forty_word_summary()


def test_validate_survey_output_accepts_allowed_citation():
    app.validate_survey_output(
        "The study reports useful findings [P0001].",
        {"P0001"},
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("The study reports useful findings.", "did not include paper_id citations"),
        ("The study cites [P9999].", "cited paper IDs not in the selected tag"),
        ("The study cites [P0001] and DOI: 10.1234/example.", "DOI"),
    ],
)
def test_validate_survey_output_rejects_invalid_citations(text, message):
    with pytest.raises(ValueError, match=message):
        app.validate_survey_output(text, {"P0001"})
