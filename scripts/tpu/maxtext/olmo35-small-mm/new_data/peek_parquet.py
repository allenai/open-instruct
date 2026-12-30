#!/usr/bin/env python3
"""Print the schema, row count and a few truncated rows of parquet files (binary columns shown as sizes)."""
import sys
import pyarrow.parquet as pq


def short(v, n=300):
  if isinstance(v, (bytes, bytearray)):
    return f"<{len(v)} bytes>"
  if isinstance(v, dict):
    return {k: short(x, n) for k, x in v.items()}
  if isinstance(v, (list, tuple)):
    return [short(x, n) for x in v[:4]] + ([f"... {len(v)} items"] if len(v) > 4 else [])
  if isinstance(v, str) and len(v) > n:
    return v[:n] + f"... [{len(v)} chars]"
  return v


for path in sys.argv[2:]:
  f = pq.ParquetFile(path)
  print(f"== {path}: {f.metadata.num_rows} rows, {f.metadata.num_row_groups} groups")
  print("   " + "; ".join(f"{fld.name}: {fld.type}" for fld in f.schema_arrow))
  batch = next(f.iter_batches(batch_size=int(sys.argv[1])))
  for row in batch.to_pylist():
    print("   ROW " + repr(short(row))[:1800])
