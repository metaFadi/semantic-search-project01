
---
title: Plant Nursery Semantic Search
emoji: 🌱
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# Plant Nursery Semantic Search & Evaluation

A GitHub-ready Streamlit application using the supplied plant corpus, 50 research queries and qrels.

## Included research data

- `data/Plant_Documents_Final.xlsx`: plant corpus (300 records).
- `data/Queries_and_Qrels.xlsx`: `Queries` and `Qrels` worksheets.

## What the app does

1. Displays the 50 predefined research queries in a dropdown.
2. Retrieves plant records using:
   - BM25 keyword retrieval
   - Dense semantic retrieval (`sentence-transformers/all-MiniLM-L6-v2`)
   - Hybrid retrieval using Reciprocal Rank Fusion (RRF, k=60)
3. Calculates qrels-based metrics for the selected query:
   - Precision@5
   - Recall@10
   - MRR@10
   - nDCG@10
4. Shows the top 10 plant results for each method, including plant ID, scientific name, retrieval score and qrels grade.
5. Offers a full 50-query benchmark and CSV exports of per-query metrics and macro-average results.

## Run locally

Python 3.10 or 3.11 recommended.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install and launch:
```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the Sentence Transformers model. A CPU is sufficient for this 300-document corpus, although first-time model setup may take a few minutes.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md`, and the `data/` folder.
3. In Streamlit Community Cloud, connect the repository.
4. Select `app.py` as the app's main file and deploy.

Check the licences and redistribution conditions of the two Excel files before making the repository public. If redistribution is not permitted, keep the files out of GitHub and modify the app to accept private/runtime uploads.

## Evaluation definitions

For Precision@5, Recall@5 and MRR@10, qrels grades 1 and 2 count as relevant. nDCG@10 uses the graded relevance values 0, 1 and 2.

Recall@5 is calculated against the relevant corpus IDs present in the supplied qrels for each query. It should be described as **recall against the supplied qrels**, not exhaustive corpus recall unless the qrels are known to cover every relevant document.

Hybrid ranking uses Reciprocal Rank Fusion:
`RRF(d) = 1/(60 + rank_BM25(d)) + 1/(60 + rank_dense(d))`.

The app reports descriptive retrieval metrics. Statistical significance testing and confidence intervals should be performed separately using per-query metric outputs.

## Important research limitations

- Similarity scores are not relevance scores; relevance metrics are calculated from the qrels.
- A plant absent from a query's qrels is treated as grade 0 in this benchmark.
- Semantic retrieval does not prove ecological suitability. Verify critical attributes such as native status and environmental requirements from authoritative botanical sources.
- Record the exact corpus, query and qrels versions, model identifier, package versions and RRF configuration in the thesis.
