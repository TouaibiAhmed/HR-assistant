# Step 1: ingestion

**Goal:** turn each CV file into short, anonymized, labelled passages stored in Qdrant.

| Stage | File (`src/hr_assistant/ingestion/`) | What it does |
|---|---|---|
| Corpus | `download.py`, `subset.py` | Downloads the Kaggle dataset, then picks 150 CVs (25 in each of 6 categories, seed 42) |
| Parse | `parser.py` | Text from PDF (PyMuPDF), DOCX (python-docx) or TXT |
| Anonymize | `anonymizer.py` | Removes e-mails, phones, URLs, addresses, header names and lines such as age or gender |
| Split | `sectioner.py` | Detects English and French headings; sections over 400 words are cut with a 50-word overlap |
| Metadata | `metadata_extractor.py` | One LLM call per CV: years, skills, degree, languages, job titles. Validated and cached |
| Index | `indexer.py` | Writes a dense and a BM25 sparse vector per passage, with its metadata |

`pipeline.py` chains these stages for one CV, and `ingest_all.py` runs it on the 150 CVs (945 passages).

**Metadata of a passage:** `chunk_id`, `candidate_id`, `section`, `category`, `years_experience`, `skills`, `upload_date`.

**Updates:** the old passages of a candidate are deleted before the new ones are written, so uploading a CV again
replaces it and never duplicates it.

```bash
python -m hr_assistant.ingestion.download
python -m hr_assistant.ingestion.subset
python -m hr_assistant.ingestion.ingest_all
```

## Likely questions

- **Why split by section?** A citation can then name the section ("experience", "skills"), and a passage stays on one topic.
- **Why anonymize before the LLM call?** The LLM is an external service: it should never receive names or contact details.
- **What is the weak point?** Names are only searched in the first lines, and years of experience come from the LLM.
