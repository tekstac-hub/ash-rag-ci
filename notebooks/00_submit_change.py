# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Submit a change request
# MAGIC Writes a change request as a JSON file into the `change_requests/incoming/` volume folder.
# MAGIC The file arrival trigger on `ash-rag-gate` picks it up within about a minute.
# MAGIC
# MAGIC Cluster: `ash-rag-cluster`, with `pytest` as its only cluster library (see README, Cluster rules).

# COMMAND ----------

dbutils.widgets.text("change_id", "CR-300")
dbutils.widgets.text("chunk_size", "300")
dbutils.widgets.text("chunk_overlap", "30")

# COMMAND ----------

import json, datetime
cat = spark.sql("SELECT current_catalog()").first()[0]
cr = {
    "change_id": dbutils.widgets.get("change_id"),
    "chunk_size": int(dbutils.widgets.get("chunk_size")),
    "chunk_overlap": int(dbutils.widgets.get("chunk_overlap")),
    "requested_by": spark.sql("SELECT current_user()").first()[0],
    "requested_at": datetime.datetime.utcnow().isoformat(),
}
path = f"/Volumes/{cat}/ash_rag/change_requests/incoming/{cr['change_id']}.json"
dbutils.fs.put(path, json.dumps(cr), overwrite=True)
print("Submitted", path)
