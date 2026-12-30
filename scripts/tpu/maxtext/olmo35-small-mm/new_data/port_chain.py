"""Turn a verbatim copy of the H319 chain (jasonr/h319/chain) into the v8 new-data chain (jasonr/v8nd/chain):
run names come from chain/runs.tsv instead of the vlr|lowlr switch; everything else in the jobs is unchanged.
Every replacement must match exactly the expected number of times, or nothing is written."""
import pathlib, sys
CH = pathlib.Path("/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/chain")
XL = "/weka/oe-training-default/jasonr/v8-new-data/scripts/launch_vision_extras_24c.sh"
out = {}

def sub(name, pairs):
    s = (CH / name).read_text()
    for old, new, n in pairs:
        assert s.count(old) == n, (name, old[:70], s.count(old), n)
        s = s.replace(old, new)
    out[name] = s

# ---------------- go.sh ----------------
sub("go.sh", [
 ("# H319 export + eval chain for one arm (vlr | lowlr). README.md in this directory explains every step.\n",
  "# Export + eval chain for one run of the v8 new-data plan (H321 to H326). KEY (called ARM below) is the first column of\n"
  "# chain/runs.tsv. A copy of the H319 chain (jasonr/h319/chain, another session's) with the run names taken from\n"
  "# runs.tsv and four more eval jobs (the benchmarks reported beside the suite). README.md explains every step.\n", 1),
 ("resumes from h319/ARM/state", "resumes from v8nd/KEY/state", 1),
 ("submits nothing. Writes h319/ARM/dryrun/ only.", "submits nothing. Writes v8nd/KEY/dryrun/ only.", 1),
 ("Records: h319/ARM/records/vision_c24_eval_jobs.txt (Rustin's line format).",
  "Records: v8nd/KEY/records/vision_c24_eval_jobs.txt (Rustin's line format)\n# and vision_extras_jobs.txt (CharXiv, MathVista, OmniDocBench, screen suite; same line format).", 1),
 ("# Records: h319/ARM/records/launched_h319ARM.tsv (58 dev cells) and agentic_h319ARM.tsv (5), v8v5's TSV format.",
  "# Records: v8nd/KEY/records/launched_KEY.tsv (58 dev cells) and agentic_KEY.tsv (5), v8v5's TSV format.", 1),
 ("ARM=${1:?usage: go.sh vlr|lowlr [--dry-run|--status|--run]}; MODE=${2:-start}\n"
  "case $ARM in vlr) RUN_NAME=h319-v5-vlr-8x8x8-s0 ;; lowlr) RUN_NAME=h319-v5-lowlr-4x8x8-s0 ;; *) echo \"ARM must be vlr or lowlr\" >&2; exit 2 ;; esac\n"
  "STEP=11087; TAG=h319$ARM; MT=h319-v5-$ARM; WS=ai2/oe-olmo3p5-mt\n"
  "J=/weka/olmo-3p5-post-checkpoints/jasonr; CH=$J/h319/chain; A=$J/h319/$ARM; VRUN=$A/vision\n",
  "ARM=${1:?usage: go.sh KEY [--dry-run|--status|--run]   (KEY: first column of chain/runs.tsv)}; MODE=${2:-start}\n"
  "J=/weka/olmo-3p5-post-checkpoints/jasonr; CH=$J/v8nd/chain\n"
  "# runs.tsv: key, TPU run name, vision model tag, TPU manifest (tab or space separated; # starts a comment line)\n"
  "read -r _key RUN_NAME MT RENDER _rest < <(awk -v k=\"$ARM\" '$1==k' $CH/runs.tsv)\n"
  "[[ -n ${RUN_NAME:-} && -n ${MT:-} && -n ${RENDER:-} ]] || { echo \"KEY '$ARM' is not in $CH/runs.tsv\" >&2; exit 2; }\n"
  "STEP=11087; TAG=$ARM; WS=ai2/oe-olmo3p5-mt\n"
  "A=$J/v8nd/$ARM; VRUN=$A/vision\n"
  f"XL={XL}   # extras launcher (4 jobs)\n", 1),
 ("id=$(bsub $SPECS/vision/export_spec.yaml h319-$ARM-s$STEP-export-cpu)", "id=$(bsub $SPECS/vision/export_spec.yaml $ARM-s$STEP-export-cpu)", 1),
 ("bash $CH/vision/launch_vision_24c.sh $ARM $VRUN/work/olmo-core-export $JF", "bash $CH/vision/launch_vision_24c.sh $MT $VRUN/work/olmo-core-export $JF", 1),
 ("local n=h319-sft-c24-fast-$MT-${t/_std10/-std10-resumable}", "local n=v8nd-sft-c24-fast-$MT-${t/_std10/-std10-resumable}", 1),
 ("    date -u +%FT%TZ > $ST/V_EVALS_LAUNCHED; log \"VISION-ALL-LAUNCHED ($(grep -cE \" rc=0 \" $JF) jobs in $JF)\"\n  fi\n",
  "    date -u +%FT%TZ > $ST/V_EVALS_LAUNCHED; log \"VISION-ALL-LAUNCHED ($(grep -cE \" rc=0 \" $JF) jobs in $JF)\"\n  fi\n"
  "  # The benchmarks reported beside the suite: 4 more jobs on the same export. They do not gate the suite's marker;\n"
  "  # a re-run of go.sh submits whatever is missing (the launcher skips tags that already have an id).\n"
  "  if [[ ! -f $ST/V_EXTRAS_LAUNCHED ]]; then\n"
  "    local XF=$REC/vision_extras_jobs.txt\n"
  "    bash $XL $MT $VRUN/work/olmo-core-export $XF >> $LOGD/v_extras_launch.log 2>&1\n"
  "    if [[ $(grep -cE \"^$MT \\S+ 01[A-Z0-9]{24} rc=0 \" $XF 2>/dev/null) -ge 4 ]]; then date -u +%FT%TZ > $ST/V_EXTRAS_LAUNCHED; log \"EXTRAS-LAUNCHED (4 jobs in $XF)\"\n"
  "    else log \"extras launch incomplete (logs/v_extras_launch.log); re-run go.sh $ARM to submit the rest\"; fi\n"
  "  fi\n", 1),
 ("echo \"== vision jobs: $(grep -c ' rc=0 ' $REC/vision_c24_eval_jobs.txt 2>/dev/null || echo 0)/11; dev cells:",
  "echo \"== vision jobs: $(grep -c ' rc=0 ' $REC/vision_c24_eval_jobs.txt 2>/dev/null || echo 0)/11; extras: $(grep -c ' rc=0 ' $REC/vision_extras_jobs.txt 2>/dev/null || echo 0)/4; dev cells:", 1),
])

# ---------------- render.py ----------------
sub("render.py", [
 ('"""Render every Beaker spec of the H319 chain for one arm, and check each against the v5 spec it copies.\n\n'
  "  render.py ARM OUT_DIR        (ARM: vlr | lowlr; run with a python that has PyYAML, e.g. abhishekr/h269-gate1/venv)\n",
  '"""Render every Beaker spec of the v8 new-data chain for one run, and check each against the v5 spec it copies.\n\n'
  "  render.py KEY OUT_DIR        (KEY: first column of chain/runs.tsv; run with a python that has PyYAML, e.g.\n"
  "                               abhishekr/h269-gate1/venv). A copy of the H319 chain's render.py; KEY is called ARM below.\n", 1),
 ("Every rendered spec must, after mapping the h319 names/paths back to v5's,", "Every rendered spec must, after mapping this run's names/paths back to v5's,", 1),
 ('assert ARM in ("vlr", "lowlr"), ARM\n', "", 1),
 ('CH = pathlib.Path(f"{W}/h319/chain")\n'
  'A = f"{W}/h319/{ARM}"                      # arm root: text staging/export here, vision RUN dir at A/vision\n',
  'CH = pathlib.Path(f"{W}/v8nd/chain")\n'
  'ROWS = {l.split()[0]: l.split() for l in (CH / "runs.tsv").read_text().splitlines() if l.strip() and not l.startswith("#")}\n'
  'assert ARM in ROWS and len(ROWS[ARM]) >= 4, f"{ARM} is not in {CH}/runs.tsv"\n'
  'REL = f"v8nd/{ARM}"                        # run root under jasonr/ (the text scripts take it as their tag)\n'
  'A = f"{W}/{REL}"                           # run root: text staging/export here, vision RUN dir at A/vision\n', 1),
 ('RUN_NAME = {"vlr": "h319-v5-vlr-8x8x8-s0", "lowlr": "h319-v5-lowlr-4x8x8-s0"}[ARM]\n', 'RUN_NAME = ROWS[ARM][1]\n', 1),
 ('TAG = f"h319{ARM}"                         # text tag: launched_<TAG>.tsv, cell names <TAG>-textguard-...\n',
  'TAG = ARM                                  # text tag: launched_<TAG>.tsv, cell names <TAG>-textguard-...\n', 1),
 ('MT = f"h319-v5-{ARM}"                      # vision model tag\n', 'MT = ROWS[ARM][2]                          # vision model tag\n', 1),
 ('(f"h319-{ARM}-s{STEP}-export-cpu", "rustins-v8-v5-3p0b-s11087-export-cpu")', '(f"{ARM}-s{STEP}-export-cpu", "rustins-v8-v5-3p0b-s11087-export-cpu")', 1),
 ('(f"h319-sft-c24-fast-{MT}-", "rustins-sft-c24-fast-v8-v5-3p0b-")', '(f"v8nd-sft-c24-fast-{MT}-", "rustins-sft-c24-fast-v8-v5-3p0b-")', 1),
 ('f"H319 {MT} (copy of rustin v8-v5-3p0b cot_mmmupro_parallel/{src}) MMMU-Pro"', 'f"{MT} (copy of rustin v8-v5-3p0b cot_mmmupro_parallel/{src}) MMMU-Pro"', 1),
 ('f"{CH}/text/convert_v8.sh h319/{ARM} {STEP}"', 'f"{CH}/text/convert_v8.sh {REL} {STEP}"', 1),
 ('f"{CH}/text/go_hf_v8.sh h319/{ARM} {A}/step{STEP} {STEP} {VRUN}/work/hf_text"', 'f"{CH}/text/go_hf_v8.sh {REL} {A}/step{STEP} {STEP} {VRUN}/work/hf_text"', 1),
])

# ---------------- dryrun.sh ----------------
sub("dryrun.sh", [
 ("writes only h319/ARM/dryrun/.", "writes only v8nd/KEY/dryrun/.", 1),
 ("R=$J/h319/h319-v5-$ARM-$( [[ $ARM == vlr ]] && echo 8x8x8 || echo 4x8x8 ).yaml\n", "R=$RENDER\n", 1),
 ('C = "/weka/olmo-3p5-post-checkpoints/jasonr/h319/chain/vision/cot/orig/"', 'C = "/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/chain/vision/cot/orig/"', 1),
 ("COLUMNS=400 bash $CH/vision/launch_vision_24c.sh $ARM $RV5/work/olmo-core-export $DR/vision_jobs.txt --dry-run | tail -1\n",
  "COLUMNS=400 bash $CH/vision/launch_vision_24c.sh $MT $RV5/work/olmo-core-export $DR/vision_jobs.txt --dry-run | tail -1\n", 1),
 ('[[ ! -s $DR/vision_jobs.txt ]] && ok "dry run recorded no job ids" || bad "dry run wrote job ids"\n',
  '[[ ! -s $DR/vision_jobs.txt ]] && ok "dry run recorded no job ids" || bad "dry run wrote job ids"\n'
  'COLUMNS=400 bash $XL $MT $RV5/work/olmo-core-export $DR/extras_jobs.txt --dry-run > $DR/extras_dry.log 2>&1\n'
  '[[ $(grep -c "^DRYRUN $MT .* rc=0 " $DR/extras_dry.log) == 4 && ! -s $DR/extras_jobs.txt ]] && ok "extras launcher: 4 tags dry-run rc=0 (charxiv, mathvista, omnidoc, screens), no job ids recorded" || bad "extras launcher dry run (see $DR/extras_dry.log)"\n', 1),
 ('ok "patched text.py regex maps h319vlr/h319lowlr dev + tblite cell names to arms; v8v5 unchanged"', 'ok "text.py name pattern maps this chain\'s dev + tblite cell names to their run key; v8v5 unchanged"', 1),
 ('R = r"(?:h306-textguard-(v1|v4fix)|(h308|h316r1|v8v5|v8h273|h319vlr|h319lowlr)-textguard)-(?:v2-)?(.*)"\n'
  'for n, arm, cell in (("h319vlr-textguard-v2-ifeval", "h319vlr", "ifeval"), ("h319lowlr-textguard-tblite-d2", "h319lowlr", "tblite-d2"), ("v8v5-textguard-v2-mmlu", "v8v5", "mmlu")):\n',
  'R = r"(?:h306-textguard-(v1|v4fix)|(h308|h316r1|v8v5|v8h273|h319vlr|h319lowlr|h32[0-9][a-z0-9]*)-textguard)-(?:v2-)?(.*)"\n'
  'for n, arm, cell in (("h321s1-textguard-v2-ifeval", "h321s1", "ifeval"), ("h322parse10-textguard-tblite-d2", "h322parse10", "tblite-d2"), ("h319vlr-textguard-v2-ifeval", "h319vlr", "ifeval"), ("v8v5-textguard-v2-mmlu", "v8v5", "mmlu")):\n', 1),
])

# ---------------- vision launcher + export template ----------------
sub("vision/launch_vision_24c.sh", [
 ("# H319 copy of rustin/mmsft/runs/v8-v5-3p0b/launch_vision_24c.sh (verbatim original: orig/launch_vision_24c.sh): names and\n",
  "# v8 new-data copy (via the H319 chain) of rustin/mmsft/runs/v8-v5-3p0b/launch_vision_24c.sh (verbatim original: orig/launch_vision_24c.sh): names and\n", 1),
 ("#   launch_vision_24c.sh ARM MODEL_PATH OUT_FILE [--dry-run]", "#   launch_vision_24c.sh MODEL_TAG MODEL_PATH OUT_FILE [--dry-run]", 1),
 ('ARM=${1:?vlr|lowlr}; MODEL_PATH=${2:?olmo-core-export dir}; OUT_FILE=${3:?jobs file}; DRY=${4:-}\nMODEL_TAG="h319-v5-$ARM"\n',
  'MODEL_TAG=${1:?vision model tag (third column of chain/runs.tsv)}; MODEL_PATH=${2:?olmo-core-export dir}; OUT_FILE=${3:?jobs file}; DRY=${4:-}\n', 1),
 ('local grp=(-g "olmo35-mmsft-h319-v5-$ARM-c24") mode=(--yes)', 'local grp=(-g "olmo35-mmsft-$MODEL_TAG-c24") mode=(--yes)', 1),
 ('local exp_name="h319-sft-c24-fast-${MODEL_TAG}-${tag}"', 'local exp_name="v8nd-sft-c24-fast-${MODEL_TAG}-${tag}"', 1),
])
sub("vision/export_spec.tmpl.yaml", [
 ('description: "H319 @ARM@ (@RUN_NAME@, step @STEP@)', 'description: "@ARM@ (@RUN_NAME@, step @STEP@)', 1),
 ("  - name: h319-@ARM@-s@STEP@-export-cpu", "  - name: @ARM@-s@STEP@-export-cpu", 1),
])

# ---------------- text scripts ----------------
sub("text/go_hf_v8.sh", [
 ("is h319/chain/text; <tag> is a path under jasonr/ (h319/vlr, h319/lowlr).", "is v8nd/chain/text; <tag> is a path under jasonr/ (v8nd/<key>).", 1),
 ("SRC=/weka/olmo-3p5-post-checkpoints/jasonr/h319/chain/text", "SRC=/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/chain/text", 1),
])
sub("text/convert_v8.sh", [
 ("paths only: sources from h319/chain/src (same", "paths only: sources from v8nd/chain/src (same", 1),
 ("unpack_params.py from h319/chain/text. TAG is a path under jasonr/ (h319/vlr, h319/lowlr).", "unpack_params.py from v8nd/chain/text. TAG is a path under jasonr/ (v8nd/<key>).", 1),
 ("cp -r $D/h319/chain/src/. /tmp/src/", "cp -r $D/v8nd/chain/src/. /tmp/src/", 1),
 ("python $D/h319/chain/text/unpack_params.py $D/$TAG/items_raw", "python $D/v8nd/chain/text/unpack_params.py $D/$TAG/items_raw", 1),
])

# ---------------- tools ----------------
sub("tools/textstat.py", [
 ('T="/weka/oe-training-default/jasonr/h306abl/textguard/"; H9="/weka/olmo-3p5-post-checkpoints/jasonr/h319/"\n',
  'T="/weka/oe-training-default/jasonr/h306abl/textguard/"; H9="/weka/olmo-3p5-post-checkpoints/jasonr/h319/"; ND="/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/"\n', 1),
 ('def files(a):\n',
  'def files(a):\n'
  '    if __import__("os").path.isdir(ND+a+"/records"): R=ND+a+"/records/"; return [R+f"launched_{a}.tsv"]+([R+f"agentic_{a}.tsv"] if __import__("os").path.exists(R+f"agentic_{a}.tsv") else [])   # v8 new-data chain: run keys\n', 1),
])
sub("tools/text.py", [
 ('for f in glob.glob("/weka/olmo-3p5-post-checkpoints/jasonr/h319/*/records/*_h319*.tsv"):',
  'ND="/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/"; NK=sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(ND+"*/records"))   # v8 new-data chain: run keys\n'
  'for f in glob.glob("/weka/olmo-3p5-post-checkpoints/jasonr/h319/*/records/*_h319*.tsv")+[x for k in NK for x in glob.glob(ND+k+"/records/*_"+k+".tsv")]:', 1),
 ('d=("/weka/olmo-3p5-post-checkpoints/jasonr/h319/results/" if n.startswith("h319") else O)+n',
  'd=("/weka/olmo-3p5-post-checkpoints/jasonr/h319/results/" if n.startswith("h319") else ND+"results/" if n.split("-textguard")[0] in NK else O)+n', 1),
 ('(h308|h316r1|v8v5|v8h273|h319vlr|h319lowlr)-textguard)', '(h308|h316r1|v8v5|v8h273|h319vlr|h319lowlr|h32[0-9][a-z0-9]*)-textguard)', 1),
 ('A=["v1","v4fix","h308","h316r1","v8h273","v8v5","h319vlr","h319lowlr"]', 'A=["v1","v4fix","h308","h316r1","v8h273","v8v5","h319vlr","h319lowlr"]+NK', 1),
])

for name, s in out.items():
    (CH / name).write_text(s)
print("patched", len(out), "files")
