# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Read the next change request (gate task `read_change`)
# MAGIC Takes the oldest JSON file in `incoming/`, validates it, moves it to `processed/`,
# MAGIC and publishes `change_id`, `chunk_size` and `chunk_overlap` as task values.
# MAGIC
# MAGIC Cluster: `ash-rag-cluster`, with `pytest` as its only cluster library (see README, Cluster rules).

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import re

def validate_change(cr):
    """Return the cleaned change request or raise ValueError naming the problem."""
    for key in ("change_id", "chunk_size", "chunk_overlap"):
        if key not in cr:
            raise ValueError(f"Change request is missing '{key}'")
    cid = str(cr["change_id"]).strip()
    if not re.fullmatch(r"CR-[A-Za-z0-9-]{1,30}", cid):
        raise ValueError(f"change_id '{cid}' must look like CR-300")
    size, overlap = int(cr["chunk_size"]), int(cr["chunk_overlap"])
    if not 50 <= size <= 4000:
        raise ValueError(f"chunk_size {size} must be between 50 and 4000")
    if not 0 <= overlap < size:
        raise ValueError(f"chunk_overlap {overlap} must be >= 0 and smaller than chunk_size")
    return {"change_id": cid, "chunk_size": size, "chunk_overlap": overlap}

# COMMAND ----------

files = sorted([f for f in dbutils.fs.ls(INCOMING) if f.name.endswith(".json")],
               key=lambda f: f.modificationTime)
if not files:
    raise RuntimeError(f"No change request in {INCOMING}. Submit one with 00_submit_change.")

f = files[0]
with open(f.path.replace("dbfs:", "")) as fh:
    cr = validate_change(json.load(fh))

stamp = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%S")
dbutils.fs.mv(f.path, f"{PROCESSED}{stamp}_{f.name}")

for key, value in cr.items():
    dbutils.jobs.taskValues.set(key=key, value=str(value))
print("Change request:", cr, "| still waiting:", len(files) - 1)
