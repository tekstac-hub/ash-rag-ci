# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Run the rag_lib unit tests
# MAGIC Runs every test in `tests/`. In the gate job this is the `unit_tests` task: if any test fails, the run stops here.
# MAGIC
# MAGIC Cluster: `ash-rag-cluster`, with `pytest` as its only cluster library (see README, Cluster rules).

# COMMAND ----------

# MAGIC %pip install -q pytest

# COMMAND ----------

import os, sys, subprocess

repo_root = os.path.abspath("..")             # notebooks/ is one level below the repo root
tests_dir = os.path.join(repo_root, "tests")

cmd = [sys.executable, "-m", "pytest", tests_dir, "-vv", "-p", "no:cacheprovider"]

# pytest runs in its own process, so pass settings through the environment:
#  - PYTHONDONTWRITEBYTECODE: workspace folders do not allow __pycache__ folders
#  - PYTHONPATH: lets the tests import rag_lib from the repo root
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=repo_root)

proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
print(proc.stdout)
if proc.stderr:
    print(proc.stderr)

if proc.returncode != 0:
    raise AssertionError(f"Unit tests failed (pytest exit code {proc.returncode}). See the output above.")
print("All unit tests passed")
