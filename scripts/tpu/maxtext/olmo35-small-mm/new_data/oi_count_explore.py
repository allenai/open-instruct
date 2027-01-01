#!/usr/bin/env python3
"""oi_count_explore.py: statistics the H325 build rules are chosen from (no rows are written for training).

Clean pair := (image, class) whose boxes are all manually drawn (xclick), none a group-of, depiction or inside box, no
unknown attribute, and whose image has no box of an ancestor or descendant class (so the class's boxes are the count).
Prints per class: clean pairs and their count distribution. Run with python -I.
"""
import pyarrow.parquet as pq, numpy as np, json, csv, collections, sys
W = "/weka/oe-training-default/jasonr/v8-new-data/sources/oi_count/work/"
A = "/weka/oe-training-default/jasonr/v8-new-data/raw/openimages_v7/annotations/"
t = pq.read_table(W + "pairs.parquet").to_pandas()
names = {r[0]: r[1] for r in csv.reader(open(A + "oidv7-class-descriptions-boxable.csv"))}
H = json.load(open(A + "bbox_labels_600_hierarchy.json"))
children = collections.defaultdict(set)
def walk(node):
    for key in ("Subcategory", "Part"):
        for c in node.get(key, []):
            if key == "Subcategory": children[node["LabelName"]].add(c["LabelName"])
            walk(c)
walk(H)
desc = {}
def descendants(m):
    if m not in desc:
        d = set()
        for c in children.get(m, ()): d |= {c} | descendants(c)
        desc[m] = d
    return desc[m]
anc = collections.defaultdict(set)
for m in list(names):
    for d in descendants(m): anc[d].add(m)
anc.pop(None, None)
related = {m: (descendants(m) | anc[m]) - {"/m/0bl9f"} for m in names}   # /m/0bl9f = Entity (root)
# per image: set of labels with boxes
by_img = t.groupby("image_id")["label"].agg(list)
lab_sets = by_img.to_dict()
conflict = np.fromiter((bool(related.get(l, set()) & set(lab_sets[i])) for i, l in zip(t["image_id"].values, t["label"].values)), dtype=bool, count=len(t))
t["conflict"] = conflict
clean = (t.n_activemil == 0) & (t.n_group == 0) & (t.n_depiction == 0) & (t.n_inside == 0) & (t.n_unknown_attr == 0) & ~t.conflict
print("pairs %d; xclick-only %d; + no group/depiction/inside/unknown %d; + no related class in the image %d" % (
    len(t), (t.n_activemil == 0).sum(), ((t.n_activemil == 0) & (t.n_group == 0) & (t.n_depiction == 0) & (t.n_inside == 0) & (t.n_unknown_attr == 0)).sum(), clean.sum()))
c = t[clean]
c.to_parquet(W + "pairs_clean_explore.parquet")
rows = []
for lab, g in c.groupby("label"):
    v = g.n.values
    rows.append((len(v), names.get(lab, lab), (v == 1).sum(), (v == 2).sum(), (v == 3).sum(), ((v >= 4) & (v <= 5)).sum(), ((v >= 6) & (v <= 10)).sum(), (v > 10).sum(), "non-leaf" if children.get(lab) else ""))
rows.sort(reverse=True)
top = int(sys.argv[1]) if len(sys.argv) > 1 else 60
print("class | clean pairs | n=1 | 2 | 3 | 4-5 | 6-10 | >10")
for r in rows[:top]:
    print("%s | %d | %d | %d | %d | %d | %d | %d %s" % (r[1], r[0], r[2], r[3], r[4], r[5], r[6], r[7], r[8]))
print("classes with clean pairs:", len(rows), "; pairs with count>=2:", sum(r[0] - r[2] for r in rows))
json.dump([[r[1], int(r[0]), int(r[2]), int(r[3]), int(r[4]), int(r[5]), int(r[6]), int(r[7]), r[8]] for r in rows], open(W + "class_stats_explore.json", "w"))
