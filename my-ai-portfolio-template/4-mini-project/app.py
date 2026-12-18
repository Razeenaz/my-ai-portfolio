import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq


MODEL_NAME = "openai/gpt-oss-120b"
REQUIRED_COLUMNS = ["paper_id", "title", "year", "venue", "abstract"]
DEFAULT_TAXONOMY = [
    "Machine Learning",
    "Deep Learning",
    "Natural Language Processing",
    "Computer Vision",
    "Cybersecurity",
    "Internet of Things",
    "Healthcare AI",
    "Data Mining",
    "Robotics",
    "Cloud Computing",
    "Human-Computer Interaction",
    "Renewable Energy",
    "Agriculture Technology",
    "Other",
]
BATCH_SIZE = 5
SURVEY_ROW_LIMIT = 25
MAX_AI_ATTEMPTS = 3


def load_prompt(name: str) -> str:
    prompt_path = Path(__file__).resolve().parent / "prompts" / name
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def get_groq_api_key() -> str:
    load_dotenv()
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
    return key or os.getenv("GROQ_API_KEY", "")


def parse_taxonomy(text: str) -> list[str]:
    tags = []
    for item in text.split(","):
        tag = item.strip()
        if tag and tag not in tags:
            tags.append(tag)
    if "Other" not in tags:
        tags.append("Other")
    return tags


def validate_dataframe(df: pd.DataFrame) -> list[str]:
    errors = []
    if df.empty:
        errors.append("The uploaded CSV is empty.")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
        return errors

    empty_columns = [
        column
        for column in REQUIRED_COLUMNS
        if df[column].isna().all() or df[column].astype(str).str.strip().eq("").all()
    ]
    if empty_columns:
        errors.append("These required columns contain no values: " + ", ".join(empty_columns))

    if df["paper_id"].duplicated().any():
        errors.append("paper_id values must be unique.")

    if df["year"].notna().any():
        parsed_year = pd.to_numeric(df["year"], errors="coerce")
        if parsed_year.isna().any():
            errors.append("year must contain numeric values.")
    return errors


def extract_json_array(content: str) -> list[dict]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError("The AI response was not a JSON array.")
    return parsed


def validate_ai_rows(
    parsed_rows: list[dict],
    expected_ids: list[str],
    taxonomy: list[str],
) -> list[dict]:
    if len(parsed_rows) != len(expected_ids):
        raise ValueError(
            f"Expected {len(expected_ids)} AI records but received {len(parsed_rows)}."
        )

    expected_set = set(expected_ids)
    seen_ids = set()
    taxonomy_set = set(taxonomy)
    validated = []

    for item in parsed_rows:
        if not isinstance(item, dict):
            raise ValueError("The AI response contained a non-object record.")
        paper_id = item.get("paper_id")
        tags = item.get("tags")
        summary = item.get("summary")

        if paper_id not in expected_set or paper_id in seen_ids:
            raise ValueError("The AI response contained an unknown or duplicate paper_id.")
        seen_ids.add(paper_id)

        if not isinstance(tags, list) or not 1 <= len(tags) <= 3:
            raise ValueError(f"{paper_id}: tags must be a list of 1 to 3 items.")
        if len(set(tags)) != len(tags) or any(tag not in taxonomy_set for tag in tags):
            raise ValueError(f"{paper_id}: tags must be unique and belong to the taxonomy.")

        if not isinstance(summary, str):
            raise ValueError(f"{paper_id}: summary must be text.")
        word_count = len(summary.split())
        if word_count != 40:
            raise ValueError(f"{paper_id}: summary must contain exactly 40 words.")

        validated.append(
            {
                "paper_id": paper_id,
                "tags": tags,
                "summary": summary.strip(),
            }
        )

    if seen_ids != expected_set:
        raise ValueError("The AI response omitted one or more paper_id values.")
    return validated


def call_groq(client: Groq, prompt: str, max_tokens: int) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=max_tokens,
        reasoning_effort="low",
        reasoning_format="hidden",
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("The Groq API returned an empty response.")
    return content


def classify_and_summarize(
    df: pd.DataFrame,
    taxonomy: list[str],
    client: Groq,
    progress_callback=None,
) -> pd.DataFrame:
    prompt_template = load_prompt("classification_summary_v2.txt")
    all_results = []
    total_batches = (len(df) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_number, start in enumerate(range(0, len(df), BATCH_SIZE), start=1):
        batch = df.iloc[start : start + BATCH_SIZE]
        rows = batch[["paper_id", "title", "abstract"]].to_dict(orient="records")
        prompt = prompt_template.replace(
            "{taxonomy}", json.dumps(taxonomy, ensure_ascii=False)
        ).replace("{rows_json}", json.dumps(rows, ensure_ascii=False))
        expected_ids = [str(value) for value in batch["paper_id"].tolist()]

        last_error = None
        for attempt in range(MAX_AI_ATTEMPTS):
            try:
                attempt_prompt = prompt
                if attempt > 0:
                    attempt_prompt += (
                        "\n\nCorrection: the previous response was invalid because "
                        "one or more summaries did not contain exactly 40 words. "
                        "Count whitespace-separated words in every summary and "
                        "rewrite any summary that is not exactly 40 words."
                    )
                content = call_groq(client, attempt_prompt, max_tokens=1536)
                parsed = extract_json_array(content)
                all_results.extend(
                    validate_ai_rows(parsed, expected_ids, taxonomy)
                )
                break
            except ValueError as exc:
                last_error = exc
                if attempt == MAX_AI_ATTEMPTS - 1:
                    raise ValueError(
                        f"AI output remained invalid after {MAX_AI_ATTEMPTS} attempts: "
                        f"{last_error}"
                    ) from exc
        else:
            raise ValueError(f"AI output was invalid: {last_error}")

        if progress_callback:
            progress_callback(batch_number / total_batches)

    result_df = pd.DataFrame(all_results)
    return df.merge(result_df, on="paper_id", how="left", validate="one_to_one")


def validate_survey_output(text: str, allowed_ids: set[str]) -> None:
    if not text.strip():
        raise ValueError("The Groq API returned an empty survey.")
    citations = re.findall(r"\[([^\]]+)\]", text)
    if not citations:
        raise ValueError("The survey did not include paper_id citations.")
    invalid = sorted(set(citations) - allowed_ids)
    if invalid:
        raise ValueError("The survey cited paper IDs not in the selected tag: " + ", ".join(invalid))
    if re.search(r"\bdoi\s*:|10\.\d{4,9}/", text, flags=re.IGNORECASE):
        raise ValueError("The survey included a DOI or reference-like identifier.")


def generate_survey(
    selected_tag: str,
    papers: pd.DataFrame,
    client: Groq,
) -> str:
    survey_prompt = load_prompt("survey.txt")
    rows = papers[
        ["paper_id", "title", "year", "venue", "summary"]
    ].to_dict(orient="records")
    prompt = survey_prompt.replace(
        "{selected_tag}", selected_tag
    ).replace("{rows_json}", json.dumps(rows, ensure_ascii=False))
    content = call_groq(client, prompt, max_tokens=1200)
    validate_survey_output(content, set(papers["paper_id"].astype(str)))
    return content.strip()


def render_counts(df: pd.DataFrame) -> None:
    st.subheader("Paper counts")
    year_counts = (
        pd.to_numeric(df["year"], errors="coerce")
        .dropna()
        .astype(int)
        .value_counts()
        .sort_index()
    )
    venue_counts = df["venue"].astype(str).value_counts().sort_index()

    col1, col2 = st.columns(2)
    with col1:
        st.write("By year")
        st.dataframe(year_counts.rename("paper_count").to_frame(), use_container_width=True)
        st.bar_chart(year_counts)
    with col2:
        st.write("By venue")
        st.dataframe(venue_counts.rename("paper_count").to_frame(), use_container_width=True)
        st.bar_chart(venue_counts)


def render_tagged_table(df: pd.DataFrame) -> None:
    st.subheader("Tagged papers")
    available_tags = sorted(
        {tag for tags in df["tags"].tolist() for tag in tags}
    )
    year_values = sorted(pd.to_numeric(df["year"], errors="coerce").dropna().astype(int).unique())
    venue_values = sorted(df["venue"].astype(str).unique())

    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        selected_years = st.multiselect("Year", year_values)
    with filter_col2:
        selected_venues = st.multiselect("Venue", venue_values)
    with filter_col3:
        selected_tags = st.multiselect("Topic", available_tags)

    filtered = df.copy()
    if selected_years:
        filtered = filtered[
            pd.to_numeric(filtered["year"], errors="coerce").isin(selected_years)
        ]
    if selected_venues:
        filtered = filtered[filtered["venue"].astype(str).isin(selected_venues)]
    if selected_tags:
        filtered = filtered[
            filtered["tags"].apply(
                lambda tags: any(tag in tags for tag in selected_tags)
            )
        ]

    display_df = filtered[
        ["paper_id", "title", "year", "venue", "tags", "summary"]
    ].copy()
    display_df["tags"] = display_df["tags"].apply(lambda tags: ", ".join(tags))
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    trend = (
        filtered[["year", "tags"]]
        .explode("tags")
        .rename(columns={"tags": "topic"})
        .dropna()
    )
    if not trend.empty:
        trend_counts = (
            trend.groupby(["year", "topic"]).size().unstack(fill_value=0).sort_index()
        )
        st.write("Topic trend")
        st.line_chart(trend_counts)
    else:
        st.info("No topic trend is available for the current filters.")


def render_survey(df: pd.DataFrame, client: Groq) -> None:
    st.subheader("Literature survey")
    available_tags = sorted(
        {tag for tags in df["tags"].tolist() for tag in tags}
    )
    selected_tag = st.selectbox("Select a topic", available_tags)
    selected_papers = df[
        df["tags"].apply(lambda tags: selected_tag in tags)
    ].copy()
    st.caption(
        f"{len(selected_papers)} papers have the selected topic. "
        f"Survey generation sends up to {SURVEY_ROW_LIMIT} selected rows."
    )

    if st.button("Generate survey paragraph", type="primary"):
        if selected_papers.empty:
            st.error("No papers match the selected topic.")
            return
        survey_papers = selected_papers.head(SURVEY_ROW_LIMIT)
        try:
            survey = generate_survey(selected_tag, survey_papers, client)
        except Exception as exc:
            st.error(f"Survey generation failed: {exc}")
            return
        st.write(survey)


def main() -> None:
    st.set_page_config(page_title="Research Paper Classifier", layout="wide")
    st.title("Research Paper Classifier")
    st.caption(
        "Upload a non-sensitive CSV, classify papers with a fixed taxonomy, "
        "and generate faithful summaries and a cited survey."
    )

    api_key = get_groq_api_key()
    if not api_key:
        st.warning(
            "GROQ_API_KEY is not configured. Add it to Streamlit Secrets or a local .env file "
            "before running AI features."
        )

    uploaded_file = st.file_uploader(
        "Upload a CSV",
        type=["csv"],
        help="Required columns: paper_id, title, year, venue, abstract",
    )
    if uploaded_file is None:
        st.info("Upload the sample CSV or another non-sensitive CSV to begin.")
        return

    file_signature = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("file_signature") != file_signature:
        st.session_state.file_signature = file_signature
        st.session_state.processed_df = None
        st.session_state.processed_taxonomy = None

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
        return

    validation_errors = validate_dataframe(df)
    if validation_errors:
        for error in validation_errors:
            st.error(error)
        return

    st.subheader("CSV preview")
    st.dataframe(df, use_container_width=True, hide_index=True)

    taxonomy_text = st.text_area(
        "Define the fixed taxonomy (comma-separated)",
        value=", ".join(DEFAULT_TAXONOMY),
        help="Other is always included so abstracts outside the taxonomy can be handled.",
    )
    taxonomy = parse_taxonomy(taxonomy_text)
    taxonomy_key = "|".join(taxonomy)
    if st.session_state.get("processed_taxonomy") != taxonomy_key:
        st.session_state.processed_df = None
        st.session_state.processed_taxonomy = taxonomy_key

    if st.button("Run AI tagging and summaries", disabled=not api_key):
        try:
            client = Groq(api_key=api_key)
            progress = st.progress(0.0)
            status = st.empty()

            def update_progress(value: float) -> None:
                progress.progress(value)
                status.caption(f"Processed {int(value * 100)}% of batches")

            processed = classify_and_summarize(
                df, taxonomy, client, progress_callback=update_progress
            )
        except Exception as exc:
            st.error(f"AI processing failed: {exc}")
            return

        st.session_state.processed_df = processed
        st.session_state.processed_taxonomy = taxonomy_key
        st.success("AI tagging and summaries completed.")

    processed_df = st.session_state.get("processed_df")
    if processed_df is None:
        return

    render_counts(processed_df)
    render_tagged_table(processed_df)
    render_survey(processed_df, Groq(api_key=api_key))


if __name__ == "__main__":
    main()
