#!/usr/bin/env python3
"""oi_count_pairs.py ANNOTATIONS_DIR OUT_PARQUET: one row per (image, class) of Open Images V7's training boxes.

Columns: image_id, label (MID), n (boxes), n_xclick, n_activemil, n_group, n_depiction, n_inside, n_occluded,
n_truncated, n_unknown_attr (any attribute -1), min_side (smaller box side as a fraction of the image side it lies
along), min_area, max_area (fractions of the image). Nothing is filtered here: the table is what the build rules of the
counting set are chosen from and later applied to. Run with python -I (the CSV is downloaded data).
"""
import sys
import pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc, pyarrow.parquet as pq

src, out = sys.argv[1], sys.argv[2]
cols = ["ImageID", "Source", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside"]
t = pacsv.read_csv(src + "/oidv6-train-annotations-bbox.csv", convert_options=pacsv.ConvertOptions(include_columns=cols))
print("boxes", t.num_rows, flush=True)
w = pc.subtract(t["XMax"], t["XMin"]); h = pc.subtract(t["YMax"], t["YMin"])
attrs = ["IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside"]
unknown = pc.less(t[attrs[0]], 0)
for a in attrs[1:]:
    unknown = pc.or_(unknown, pc.less(t[a], 0))
t = t.append_column("side", pc.min_element_wise(w, h)).append_column("area", pc.multiply(w, h))
t = t.append_column("xclick", pc.cast(pc.equal(t["Source"], "xclick"), pa.int32()))
t = t.append_column("activemil", pc.cast(pc.equal(t["Source"], "activemil"), pa.int32()))
t = t.append_column("unknown", pc.cast(unknown, pa.int32()))
for a in attrs:
    t = t.set_column(t.schema.get_field_index(a), a, pc.cast(pc.equal(t[a], 1), pa.int32()))
print("sources:", pc.value_counts(t["Source"]).to_pylist(), flush=True)
g = t.group_by(["ImageID", "LabelName"]).aggregate([
    ("side", "count"), ("xclick", "sum"), ("activemil", "sum"), ("IsGroupOf", "sum"), ("IsDepiction", "sum"), ("IsInside", "sum"),
    ("IsOccluded", "sum"), ("IsTruncated", "sum"), ("unknown", "sum"), ("side", "min"), ("area", "min"), ("area", "max")])
g = g.rename_columns(["image_id", "label", "n", "n_xclick", "n_activemil", "n_group", "n_depiction", "n_inside", "n_occluded", "n_truncated",
                      "n_unknown_attr", "min_side", "min_area", "max_area"])
pq.write_table(g, out, compression="zstd")
print("pairs", g.num_rows, "images", pc.count_distinct(g["image_id"]).as_py(), "classes", pc.count_distinct(g["label"]).as_py())
