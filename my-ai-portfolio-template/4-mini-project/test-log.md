# Test Log

The app was not executed because the requested implementation-only workflow does not
include running tests. The table below is a ready-to-use test log for the explicit
app run. Fill in `Actual / Result` and `Pass / Fail` after running the app.

| # | Test input / edge case | Expected result | Actual / Result | Pass / Fail |
|---|---|---|---|---|
| 1 | Valid sample CSV | Preview, counts, tags, summaries, and survey all render | Not run | Pending |
| 2 | Empty CSV | Clear empty-file error | Not run | Pending |
| 3 | Wrong columns | Clear missing-column error | Not run | Pending |
| 4 | Missing paper_id values | Clear validation error | Not run | Pending |
| 5 | Duplicate paper_id values | Clear duplicate-ID error | Not run | Pending |
| 6 | Non-numeric year | Clear year validation error | Not run | Pending |
| 7 | Abstract outside the taxonomy | Uses `Other` or an existing exact taxonomy label | Not run | Pending |
| 8 | Very long abstract | Produces exactly 40 words without truncating unsupported facts | Not run | Pending |
| 9 | Invalid Groq JSON output | Clear invalid-output error | Not run | Pending |
| 10 | Missing GROQ_API_KEY | Clear Secrets/.env configuration warning | Not run | Pending |

## Ten tag comparisons with manual judgement

These expected tags are based on the synthetic sample titles and keywords.
Actual tags and pass/fail fields remain pending until the explicit app run.

| Paper ID | Expected tag(s) from manual judgement | Actual AI tag(s) | Pass / Fail |
|---|---|---|---|
| P0001 | Machine Learning | Not run | Pending |
| P0002 | Deep Learning | Not run | Pending |
| P0003 | Natural Language Processing | Not run | Pending |
| P0004 | Cybersecurity | Not run | Pending |
| P0005 | Internet of Things | Not run | Pending |
| P0006 | Renewable Energy | Not run | Pending |
| P0007 | Healthcare AI | Not run | Pending |
| P0008 | Data Mining | Not run | Pending |
| P0009 | Robotics | Not run | Pending |
| P0010 | Agriculture Technology | Not run | Pending |

## Prompt improvement and re-test

The only prompt change was from `classification_summary_v1.txt` to
`classification_summary_v2.txt`. V2 explicitly requires exact taxonomy labels,
exactly 40 words, and `Other` for an abstract outside the taxonomy.

Re-test status: **Pending because tests were not executed.** A final report must
record whether the change helped after the user runs the app explicitly.
