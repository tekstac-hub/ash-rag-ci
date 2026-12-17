# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Build the candidate knowledge base
# MAGIC Chunks `kb_docs` with `rag_lib` using the proposed settings, embeds every chunk, and overwrites `kb_chunks_candidate`.
# MAGIC The live tables are not touched.
# MAGIC
# MAGIC Cluster: `ash-rag-cluster`, with `pytest` as its only cluster library (see README, Cluster rules).

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

change_id = widget("change_id", "BASELINE")
chunk_size = int(widget("chunk_size", "200"))
chunk_overlap = int(widget("chunk_overlap", "20"))

from rag_lib import chunk_text   # fails here if Step 3.1 is not done
candidate = build_chunks(change_id, chunk_size, chunk_overlap)
candidate.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{S}.kb_chunks_candidate")

n = spark.table(f"{S}.kb_chunks_candidate").count()
print(f"{change_id}: {n} chunks at chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
