# Databricks notebook source
# MAGIC %md
# MAGIC # Shared settings and helpers (do not edit)
# MAGIC Every lab notebook loads this with `%run ./_common`.

# COMMAND ----------

import os, sys, json, time, datetime
import numpy as np

CATALOG = spark.sql("SELECT current_catalog()").first()[0]
if CATALOG in ("hive_metastore", "spark_catalog"):
    raise RuntimeError(
        "The current catalog is the Hive metastore. Use a Unity Catalog workspace "
        "(the workspace catalog named after your workspace) and run again.")
S = f"`{CATALOG}`.ash_rag"                       # schema for all lab tables
VOL = f"/Volumes/{CATALOG}/ash_rag"              # volumes root
INCOMING = f"{VOL}/change_requests/incoming/"
PROCESSED = f"{VOL}/change_requests/processed/"

REPO_ROOT = os.path.abspath("..")                # notebooks/ is one level below the repo root
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
sys.dont_write_bytecode = True

EMBED_MODEL = "databricks-gte-large-en"
ANSWER_MODEL = "databricks-meta-llama-3-1-8b-instruct"
JUDGE_MODEL = "databricks-gemma-3-12b"
TOP_K = 3                 # chunks retrieved per question
CONTEXT_WORDS = 400       # context budget given to the answer model

# COMMAND ----------

def get_chunker():
    """Return chunk_text and truncate_words from rag_lib, or from legacy.helpers before Step 3.1."""
    try:
        from rag_lib import chunk_text, truncate_words
    except ImportError:
        from legacy.helpers import chunk_text, truncate_words
    return chunk_text, truncate_words


def add_embeddings(df, text_col="text"):
    """Add an `embedding` column using the GTE Large model through ai_query."""
    df.createOrReplaceTempView("_ash_to_embed")
    return spark.sql(
        f"SELECT *, ai_query('{EMBED_MODEL}', {text_col}) AS embedding FROM _ash_to_embed")


def build_chunks(change_id, chunk_size, chunk_overlap):
    """Chunk every document in kb_docs and return a DataFrame with embeddings."""
    chunk_text, _ = get_chunker()
    rows = []
    for d in spark.table(f"{S}.kb_docs").collect():
        for i, c in enumerate(chunk_text(d["text"], chunk_size, chunk_overlap)):
            rows.append((change_id, int(chunk_size), int(chunk_overlap), d["doc_id"], d["title"], i, c))
    cols = "change_id string, chunk_size int, chunk_overlap int, doc_id string, title string, chunk_no int, text string"
    return add_embeddings(spark.createDataFrame(rows, cols))


def openai_client():
    """OpenAI-compatible client for Databricks model serving, using this run's own identity.
    No token is stored anywhere: it is read from the notebook context at run time."""
    from openai import OpenAI
    ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
    return OpenAI(api_key=ctx.apiToken().get(), base_url=f"{ctx.apiUrl().get()}/serving-endpoints")


def with_retry(fn, attempts=8, first_wait=5):
    """Call fn(), waiting and retrying when the model returns a rate-limit error."""
    wait = first_wait
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            if i < attempts - 1 and ("429" in msg or "REQUEST_LIMIT" in msg or "rate" in msg.lower()):
                print(f"  rate limited, retrying in {wait}s")
                time.sleep(wait)
                wait = min(wait * 2, 60)
            else:
                raise


def cosine_top_k(question_vecs, chunk_vecs, k=TOP_K):
    """Indices of the k most similar chunks for each question (cosine similarity)."""
    q = np.asarray(question_vecs, dtype=float)
    c = np.asarray(chunk_vecs, dtype=float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    return np.argsort(-(q @ c.T), axis=1)[:, :k]


def widget(name, default):
    dbutils.widgets.text(name, str(default))
    return dbutils.widgets.get(name).strip()
