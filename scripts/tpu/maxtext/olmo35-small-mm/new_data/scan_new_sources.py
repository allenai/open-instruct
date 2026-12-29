#!/usr/bin/env python3
"""Run the v5 test-leak scanner (leakcheck/scripts/scan_v5_source.py) on sources of another mixture file.

  scan_new_sources.py <mixture.json> <out dir> <source> [<source> ...] [-- extra scanner arguments]

The scanner builds each source from its entry in a mixture file and hashes the images the loader would train on. It
reads the mixture path and its output directory from module constants, and its workers are forked, so setting the
constants here before calling its main() is enough. Run with PYTHONPATH=<OLMo-core>/src and HF_HUB_OFFLINE=1.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/weka/oe-training-default/jasonr/leakcheck/scripts")
import scan_v5_source as scanner  # noqa: E402


def main():
  args = sys.argv[1:]
  extra = []
  if "--" in args:
    extra = args[args.index("--") + 1:]
    args = args[:args.index("--")]
  mixture, out, sources = args[0], Path(args[1]), args[2:]
  out.mkdir(parents=True, exist_ok=True)
  (out / "hashes").mkdir(exist_ok=True)
  scanner.V5_CONFIG = mixture
  scanner.OUT = out
  scanner.WORK_DIR = str(out / "work")
  sys.argv = [sys.argv[0], "--sources", *sources, *extra]
  scanner.main()


if __name__ == "__main__":
  main()
