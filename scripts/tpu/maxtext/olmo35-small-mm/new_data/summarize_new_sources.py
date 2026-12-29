#!/usr/bin/env python3
"""Summarize a scan_new_sources.py output directory with the v5 leak check's rules (leakcheck/scripts/summarize_v5.py).

  summarize_new_sources.py <out dir> <source> [<source> ...]

Writes <out dir>/summary.json, SUMMARY.md and <source>.flagged_rows.json, exactly as the v5 summary does: exact md5
matches, verified near-duplicates (dHash <= 4 and a thumbnail difference of at most 1.5 and at most 0.2 of the eval
image's contrast), and rows that also carry a question the eval asks on the matched image.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/weka/oe-training-default/jasonr/leakcheck/scripts")
import summarize_v5 as summary  # noqa: E402


def main():
  out, sources = Path(sys.argv[1]), sys.argv[2:]
  (out / "source_order.txt").write_text("\n".join(sources) + "\n")
  (out / "source_tiers.json").write_text(json.dumps({"new": sources}, indent=1))
  summary.V5 = out
  summary.main()


if __name__ == "__main__":
  main()
