# Inputs

The four documents DuCO-Agent reads. All synthetic: every person, provider, policy and
identifier is fictional, and none of it is medical advice.

| File | What it imitates |
|---|---|
| `pt_invoice.png` | Scanned physiotherapy invoice (slightly skewed, scanner noise) |
| `mri_report.pdf` | Two-page MRI report with a text layer |
| `surgeon_estimate.jpg` | Phone photo of a surgery estimate, with handwritten notes |
| `voice_transcript.txt` | Auto-transcribed voice note stating what the couple wants |

Regenerate with `uv run python scripts/generate_inputs.py` (seeded, so the output is the same).
The content must stay in step with `tests/fixtures/extracted_cases.json`; tests check that it does.
