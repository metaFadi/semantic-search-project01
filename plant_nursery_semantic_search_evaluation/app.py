import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from rank_bm25 import BM25Okapi

st.set_page_config(page_title="Plant Nursery Search Evaluation", page_icon="🌱", layout="wide")

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PLANTS_FILE = DATA_DIR / "Plant_Documents_Final.xlsx"
QRELS_FILE = DATA_DIR / "Queries_and_Qrels.xlsx"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60
TOP_K = 10

@st.cache_data
def load_workbooks(plants_path, qrels_path):
    plants = pd.read_excel(plants_path)
    queries = pd.read_excel(qrels_path, sheet_name="Queries")
    qrels = pd.read_excel(qrels_path, sheet_name="Qrels")
    return plants, queries, qrels

@st.cache_resource
def load_embedding_model(model_name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)

@st.cache_data(show_spinner="Creating plant document embeddings (first run only)...")
def create_document_embeddings(texts_tuple, model_name):
    model = load_embedding_model(model_name)
    vectors = model.encode(
        list(texts_tuple),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    return vectors.astype(np.float32)

def tokenize(text):
    return re.findall(r"(?u)\b\w+\b", str(text).lower())

def build_bm25(documents):
    tokenized = [tokenize(text) for text in documents]
    return BM25Okapi(tokenized)

def ranking_bm25(index, query):
    scores = np.asarray(index.get_scores(tokenize(query)), dtype=float)
    order = np.argsort(-scores, kind="stable")
    return order, scores

def ranking_dense(model, doc_vectors, query):
    q_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )[0]
    scores = np.dot(doc_vectors, q_vector)
    order = np.argsort(-scores, kind="stable")
    return order, scores

def ranking_hybrid(bm25_order, dense_order, n_docs, rrf_k=RRF_K):
    # Reciprocal Rank Fusion over the complete ranked lists.
    scores = np.zeros(n_docs, dtype=float)
    for order in (bm25_order, dense_order):
        for rank, doc_index in enumerate(order, start=1):
            scores[doc_index] += 1.0 / (rrf_k + rank)
    order = np.argsort(-scores, kind="stable")
    return order, scores

def get_qrel_map(qrels, query_id):
    subset = qrels[qrels["query-id"].astype(str) == str(query_id)]
    return {
        str(row["corpus-id"]): int(row["score"])
        for _, row in subset.iterrows()
    }

def calculate_metrics(ranked_plant_ids, qrel_map, k_precision=5, k_rank=10):
    # Relevance grades 1 and 2 count as relevant for P, Recall and MRR.
    relevant_ids = {pid for pid, grade in qrel_map.items() if grade >= 1}
    top_p = list(ranked_plant_ids[:k_precision])
    top_r = list(ranked_plant_ids[:k_rank])

    p_hits = sum(pid in relevant_ids for pid in top_p)
    precision = p_hits / k_precision
    recall = p_hits / len(relevant_ids) if relevant_ids else 0.0

    reciprocal_rank = 0.0
    for rank, pid in enumerate(top_r, start=1):
        if pid in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    def dcg(grades):
        return sum((2 ** grade - 1) / np.log2(rank + 1)
                   for rank, grade in enumerate(grades, start=1))

    observed_grades = [qrel_map.get(pid, 0) for pid in top_r]
    ideal_grades = sorted(qrel_map.values(), reverse=True)[:k_rank]
    ideal_grades += [0] * (k_rank - len(ideal_grades))
    ideal_dcg = dcg(ideal_grades)
    ndcg = dcg(observed_grades) / ideal_dcg if ideal_dcg > 0 else 0.0

    return {
        "P@5": precision,
        "Recall@5": recall,
        "MRR@10": reciprocal_rank,
        "nDCG@10": ndcg,
        "Relevant in top 5": p_hits,
        "Relevant in top 10": sum(pid in relevant_ids for pid in top_r),
        "Qrels relevant total": len(relevant_ids),
    }

def make_result_frame(plants, order, scores, qrel_map, top_k=TOP_K):
    rows = []
    for rank, idx in enumerate(order[:top_k], start=1):
        row = plants.iloc[int(idx)]
        pid = str(row["plant_id"])
        rows.append({
            "Rank": rank,
            "Plant ID": pid,
            "Scientific name": row["scientific_name"],
            "Retrieval score": float(scores[int(idx)]),
            "Qrels grade": qrel_map.get(pid, 0),
            "Document text": row["document_text"],
        })
    return pd.DataFrame(rows)

def evaluate_one_query(plants, query_text, query_id, bm25_index, model, doc_vectors, qrels):
    qrel_map = get_qrel_map(qrels, query_id)
    bm_order, bm_scores = ranking_bm25(bm25_index, query_text)
    de_order, de_scores = ranking_dense(model, doc_vectors, query_text)
    hy_order, hy_scores = ranking_hybrid(bm_order, de_order, len(plants))

    rankings = {
        "BM25 keyword": (bm_order, bm_scores),
        "Dense semantic": (de_order, de_scores),
        "Hybrid RRF": (hy_order, hy_scores),
    }
    metric_rows = []
    result_frames = {}
    for method, (order, scores) in rankings.items():
        ids = plants.iloc[order]["plant_id"].astype(str).tolist()
        metrics = calculate_metrics(ids, qrel_map)
        metric_rows.append({"Method": method, **metrics})
        result_frames[method] = make_result_frame(plants, order, scores, qrel_map)
    return pd.DataFrame(metric_rows), result_frames

st.title("🌱 Plant Nursery Semantic Search & Evaluation")
st.write(
    "Select one of the 50 research queries, retrieve plant records using BM25, "
    "dense semantic search and hybrid RRF, then evaluate each ranking against the supplied qrels."
)

if not PLANTS_FILE.exists() or not QRELS_FILE.exists():
    st.error("Required Excel files are missing. Place both workbooks in the repository's data/ folder.")
    st.stop()

plants, queries, qrels = load_workbooks(str(PLANTS_FILE), str(QRELS_FILE))

required_plant_cols = {"plant_id", "scientific_name", "document_text"}
required_query_cols = {"query_id", "category", "query"}
required_qrel_cols = {"query-id", "corpus-id", "score"}
if not required_plant_cols.issubset(plants.columns):
    st.error(f"Plant workbook must contain: {sorted(required_plant_cols)}")
    st.stop()
if not required_query_cols.issubset(queries.columns):
    st.error(f"Queries sheet must contain: {sorted(required_query_cols)}")
    st.stop()
if not required_qrel_cols.issubset(qrels.columns):
    st.error(f"Qrels sheet must contain: {sorted(required_qrel_cols)}")
    st.stop()

plants = plants.copy()
queries = queries.copy()
qrels = qrels.copy()
plants["plant_id"] = plants["plant_id"].astype(str)
queries["query_id"] = queries["query_id"].astype(str)
qrels["query-id"] = qrels["query-id"].astype(str)
qrels["corpus-id"] = qrels["corpus-id"].astype(str)
qrels["score"] = pd.to_numeric(qrels["score"], errors="coerce").fillna(0).astype(int)
plants["document_text"] = plants["document_text"].fillna("").astype(str)
plants["scientific_name"] = plants["scientific_name"].fillna("").astype(str)

# Validate joins before starting retrieval.
plant_ids = set(plants["plant_id"])
qrel_plant_ids = set(qrels["corpus-id"])
unknown_qrel_ids = sorted(qrel_plant_ids - plant_ids)
unknown_query_ids = sorted(set(qrels["query-id"]) - set(queries["query_id"]))

with st.sidebar:
    st.header("Research dataset")
    st.metric("Plant documents", f"{len(plants):,}")
    st.metric("Research queries", f"{len(queries):,}")
    st.metric("Qrels judgements", f"{len(qrels):,}")
    st.caption(f"Embedding model: {EMBEDDING_MODEL}")
    st.caption(f"Hybrid fusion: RRF (k={RRF_K})")

if unknown_qrel_ids or unknown_query_ids:
    st.error("The qrels contain IDs that do not match the plant corpus or query sheet.")
    if unknown_qrel_ids:
        st.write("Unknown corpus IDs:", unknown_qrel_ids[:20])
    if unknown_query_ids:
        st.write("Unknown query IDs:", unknown_query_ids[:20])
    st.stop()

if plants["plant_id"].duplicated().any():
    st.error("Duplicate plant_id values found. Each corpus document must have a unique plant_id.")
    st.stop()

st.subheader("Select a research query")
queries = queries.sort_values("query_id")
query_options = {
    f'{row.query_id} | {row.category} | {row.query}': row.query_id
    for row in queries.itertuples(index=False)
}
selected_label = st.selectbox("Choose one of your 50 predefined queries", list(query_options.keys()))
selected_qid = query_options[selected_label]
selected_row = queries[queries["query_id"] == selected_qid].iloc[0]
st.info(f"**Query {selected_qid}:** {selected_row['query']}")

st.caption(
    "Metrics use qrels grades 1 and 2 as relevant for P@5, Recall@5 and MRR@10. "
    "nDCG@10 retains the graded relevance values 0, 1 and 2. Recall is measured against "
    "the relevant records listed in the supplied qrels."
)

run_selected = st.button("Run all three retrieval methods for this query", type="primary")
run_all = st.button("Evaluate all 50 queries (full benchmark)")

if run_selected or run_all:
    docs = tuple(plants["document_text"].tolist())
    bm25_index = build_bm25(list(docs))
    model = load_embedding_model(EMBEDDING_MODEL)
    doc_vectors = create_document_embeddings(docs, EMBEDDING_MODEL)

    if run_selected:
        with st.spinner("Running BM25, dense semantic and hybrid retrieval..."):
            metrics_df, result_frames = evaluate_one_query(
                plants, selected_row["query"], selected_qid,
                bm25_index, model, doc_vectors, qrels
            )
        st.subheader(f"Evaluation results — {selected_qid}")
        st.dataframe(
            metrics_df.style.format({
                "P@5": "{:.4f}", "Recall@5": "{:.4f}",
                "MRR@10": "{:.4f}", "nDCG@10": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )
        tabs = st.tabs(list(result_frames.keys()))
        for tab, (method, frame) in zip(tabs, result_frames.items()):
            with tab:
                st.markdown(f"**Top {TOP_K} retrieved plant records — {method}**")
                st.dataframe(
                    frame.style.format({"Retrieval score": "{:.5f}"}),
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    f"Download {method} ranking",
                    frame.to_csv(index=False).encode("utf-8"),
                    file_name=f"{selected_qid}_{method.lower().replace(' ', '_')}_ranking.csv",
                    mime="text/csv",
                    key=f"download_{selected_qid}_{method}"
                )
        st.download_button(
            "Download selected-query metric comparison",
            metrics_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_qid}_metrics_comparison.csv",
            mime="text/csv",
            key=f"metrics_{selected_qid}"
        )

    if run_all:
        all_metric_rows = []
        progress = st.progress(0)
        status = st.empty()
        for i, row in enumerate(queries.itertuples(index=False), start=1):
            status.write(f"Evaluating {row.query_id} ({i}/{len(queries)})...")
            mdf, _ = evaluate_one_query(
                plants, row.query, row.query_id,
                bm25_index, model, doc_vectors, qrels
            )
            mdf.insert(0, "Query ID", row.query_id)
            mdf.insert(1, "Category", row.category)
            all_metric_rows.append(mdf)
            progress.progress(i / len(queries))
        all_metrics = pd.concat(all_metric_rows, ignore_index=True)
        summary = (
            all_metrics.groupby("Method")[["P@5", "Recall@5", "MRR@10", "nDCG@10"]]
            .mean().reset_index()
        )
        status.success("Completed evaluation for all 50 queries.")
        st.subheader("Full benchmark: macro-average metrics across 50 queries")
        st.dataframe(
            summary.style.format({
                "P@5": "{:.4f}", "Recall@5": "{:.4f}",
                "MRR@10": "{:.4f}", "nDCG@10": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )
        st.subheader("Per-query metric results")
        st.dataframe(
            all_metrics.style.format({
                "P@5": "{:.4f}", "Recall@5": "{:.4f}",
                "MRR@10": "{:.4f}", "nDCG@10": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "Download all per-query metrics",
            all_metrics.to_csv(index=False).encode("utf-8"),
            file_name="all_50_queries_per_query_metrics.csv",
            mime="text/csv"
        )
        st.download_button(
            "Download full benchmark summary",
            summary.to_csv(index=False).encode("utf-8"),
            file_name="all_50_queries_summary_metrics.csv",
            mime="text/csv"
        )

with st.expander("Evaluation definitions and research notes"):
    st.markdown("""
    - **BM25 keyword:** lexical retrieval using token matching and BM25 ranking.
    - **Dense semantic:** Sentence Transformers embeddings with cosine similarity.
    - **Hybrid RRF:** combines the full BM25 and dense rankings using Reciprocal Rank Fusion, with fixed `k = 60`.
    - **P@5:** relevant results among the first five divided by five.
    - **Recall@5:** relevant results in the first five divided by the number of relevant corpus IDs in the qrels for that query.
    - **MRR@10:** reciprocal rank of the first relevant result in the first ten; zero if none is found.
    - **nDCG@10:** graded ranking metric using qrels grades 0, 1 and 2.

    These are qrels-based offline evaluation scores. A similarity score is not a relevance score.
    The benchmark uses the supplied qrels as the ground-truth relevance judgements. Any corpus record
    absent from a query's qrels is treated as grade 0 for this evaluation. Interpret recall as recall
    against the supplied qrels, not necessarily exhaustive relevance across every possible plant.
    """)
