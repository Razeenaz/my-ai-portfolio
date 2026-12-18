# Research Paper Classifier

A Streamlit app that uploads a CSV of research papers, validates it, assigns
1-3 tags from a fixed taxonomy, writes 40-word summaries, computes pandas
counts and filters, and generates a cited literature-survey paragraph.

## Problem and dataset source

The app helps a researcher inspect a small paper corpus without exposing the
whole CSV to the language model. The included sample CSV is
`data/paper_abstracts.csv`; it contains synthetic, non-sensitive example papers.
Upload only non-personal or non-confidential data.

## Required CSV columns

- `paper_id`
- `title`
- `year`
- `venue`
- `abstract`

`paper_id` must be unique. `year` must be numeric.

## AI workflow and prompts

1. The app validates the CSV and previews it.
2. The user defines a comma-separated taxonomy. `Other` is always included.
3. The app sends only `paper_id`, `title`, and `abstract` in batches of ten.
4. Groq returns JSON with 1-3 exact tags and a 40-word summary per paper.
5. The app validates JSON shape, paper IDs, tags, and summary word counts.
6. Pandas computes year/venue counts, filters, and topic trends.
7. Survey generation sends only the selected-tag papers and the columns
   `paper_id`, `title`, `year`, `venue`, and `summary`.

Prompts are stored in `prompts/`:

- `classification_summary_v1.txt` - original prompt
- `classification_summary_v2.txt` - app-used prompt
- `survey.txt` - survey prompt

The model used is `openai/gpt-oss-120b`. Classification and survey calls use
low reasoning effort with hidden reasoning so the final JSON or survey text is
returned in `message.content`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Create a local `.env` from `.env.example`:

```env
GROQ_API_KEY=your_key_here
```

Do not commit `.env` or any real key.

## Streamlit Community Cloud deployment

1. Push this repository to GitHub.
2. Create a Streamlit Community Cloud app from `app.py`.
3. In App Settings -> Secrets, add:

```toml
GROQ_API_KEY = "your_key_here"
```

4. Confirm the app runs end-to-end with `data/paper_abstracts.csv`.

Live app link: **Pending deployment**. A real URL will be added after deployment.

## Test results

The implementation-only request explicitly prohibited test execution. The
ready-to-use test matrix is in `test-log.md`; it has pending pass/fail fields.

## Prompt improvement and re-test

The single prompt change from V1 to V2 adds exact taxonomy-label requirements,
exact 40-word enforcement, and explicit `Other` handling. The app uses V2.
Because tests were not executed, the result is **pending**, not claimed as a
success. The explicit app run must compare V1 and V2 and record whether the
change helped.

## Responsible AI checks

- The app sends only the columns needed by each prompt.
- It never sends the entire CSV or unrelated rows.
- It validates tags against the user-defined taxonomy.
- It validates summary word count and paper IDs.
- Survey citations are checked against the selected-tag paper IDs.
- DOI/reference-like identifiers are rejected in survey output.
- The app does not fabricate references or DOI numbers.
- Counts, totals, averages, filters, and charts are computed with pandas.
- Users must upload non-sensitive data.
- AI output can be wrong; a researcher should verify important conclusions.

## Repository files

- `app.py` - Streamlit UI and Groq integration
- `requirements.txt` - Python dependencies
- `data/paper_abstracts.csv` - synthetic sample data
- `prompts/` - all prompts
- `.env.example` - key name without a secret
- `test-log.md` - test matrix and pending re-test result
