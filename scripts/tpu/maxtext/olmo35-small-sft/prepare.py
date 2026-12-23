#!/usr/bin/env python3
"""Chat parquet -> the prepacked stream train.sh reads, with C18's own tokenization and packing. CPU only.

    python prepare.py --data text/ --data medical/ --data 'agentic/pool-*.parquet' --epochs 2 \\
        --tokenizer tokenizer/ --output c18-stream

--data       chat parquet: a file, a directory (its *.parquet) or a glob; repeatable. Documents keep this order: --data
             order, then file name, then row. Each row has `messages`, a list of {role, content, reasoning_content,
             tool_calls}, and optionally `id`, `source` and `tools` (the layout of gs://posttraining-data/olmo3.5/c18).
             A row whose only message has role `document` is plain text: tokenized without the template, ends with
             end-of-text, every token trained (C18's long-context replay rows).
--epochs     whole passes over the documents. Epoch 1 packs them in --data order; epoch k > 1 first shuffles them
             with Random(f"{--seed}-epoch{k}"). The default seed, h269-c18, gives C18's own epoch 2.
--tokenizer  a directory with the tokenizer C18 rendered with (tokenizer.json 799d80b7..., chat_template.jinja
             131eee02..., tokenizer_config.json e3be3992...), e.g. a copy of
             gs://ai2-olmo-dev/post-training/tokenizers/olmo35-03c29652-c12rf-promoted.
--output     writes steps/step00001.npz ..., SHA256SUMS and, last, MANIFEST.json (its presence means the stream is
             complete), plus render/: the tokenized documents, needed only while preparing. Rerunning resumes:
             finished renders are reused and existing step files are checked against what they should hold.
--workers    tokenizing processes and writing threads (default: every CPU this process may use).
--seq-len    tokens per packed row, and the cut for longer documents (default 65,536, C18's).
--final-turn-only-sources
             comma-separated `source` names whose rows train only their last assistant turn; earlier assistant
             turns stay in the row as untrained context (render_control.py's option, open-instruct#2385). Use it for
             chat sources whose history turns carry no reasoning: trained, they render as an empty think block and
             teach the model to skip reasoning (open-instruct#2357). Token ids are unchanged; only labels change.
--subset-rows, --subset-seq
             keep only the documents that epoch 1, packed at --subset-seq tokens a row (default 65,536), puts in its
             first --subset-rows rows, then build the stream from those documents alone, in input order. With C18's
             --data, --subset-rows 265234 selects C18's half epoch (the ledger's H281 control). Needs --seq-len of at
             least --subset-seq, so that each document's length at --subset-seq is its rendered length cut there.
--pack-seed  added to each epoch's pack seed (default 0, C18's): a different seed gives the same documents in other
             rows and another row order.

Tokenization: the chat template renders the whole conversation once; assistant turns are trained (the spans come
from rendered prefixes, as MaxText's loader computes them with MAXTEXT_SFT_LABELS=prefix), everything else is not,
and no document's first token is trained. A conversation must open with a system or user turn (MaxText would train
an opening assistant turn from the template's preamble on; C18 has none) and hold an assistant turn. A document
longer than --seq-len tokens keeps its first --seq-len (MANIFEST.json counts them as `truncated`). Packing, per epoch:
whole documents into rows of --seq-len tokens by best-fit decreasing, with as many rows (a multiple of 16) as hold the
epoch's tokens at 98%, or as best-fit needs if that is more, then a seeded shuffle of the rows (seed k - 1 +
--pack-seed for epoch k); 16 rows per file, so epoch k's files follow epoch k - 1's.

Ported from the chain that built C18 (Olmo 3.5 Small's release SFT stream), unchanged in what it writes:
render_control.py (sha256 7c4da7fc...; at open-instruct#2385 for --final-turn-only-sources) with prerender.py's tool conversion (4f5b6291...), the packer
pack_layout_13082f4a.py and the epoch ordering of pack_c17.py, run as pack_c18.py (epoch-2 seed h269-c18-epoch2).
Rebuilding C18's first epoch from gs://posttraining-data/olmo3.5/c18 gives step files byte-identical to
gs://ai2-olmo-dev/post-training/data/h269-streams/c18 (with this repository's locked numpy, pyarrow and transformers).
With the default --seq-len, --pack-seed and no --final-turn-only-sources or --subset-rows, the step files, SHA256SUMS
and MANIFEST.json are what they were before those options existed.
"""

import argparse
import fcntl
import glob
import hashlib
import json
import math
import os
import random
import resource
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import parquet as pq
from transformers import AutoTokenizer

C18_SEQ = 65_536
SEQ = C18_SEQ  # --seq-len; set by main() and in each tokenizing process
ROWS_PER_FILE = 16
TOKENIZER_SHA256 = {
    "tokenizer.json": "799d80b76c4c6770c13b5958f4ec2550cb4c640c7004c1bd6a190fd37646efc1",
    "chat_template.jinja": "131eee0286746cb61d4008ca04bb947c97e9a692b2922b54c25aa7a9d5f5e13a",
    "tokenizer_config.json": "e3be3992b698456e7eb42a6d94076894ef98b7c8045b5da59f095b7977817342",
}
SPECIAL_IDS = {"<think>": 100256, "</think>": 100266}
# End-of-text closes assistant turns and replay documents; padding is never trained. Checked as loaded, so a sidecar
# file (special_tokens_map.json) cannot change them.
EOS_ID, PAD_ID = 100257, 100277
# The pinned template's own default system line. prerender.py had "[CUTOFF_DATE]" here, from an older template; it
# is used only for a row with `tools` and no system message, and C18's upload has none.
DEFAULT_SYSTEM = (
    "You are Olmo, a helpful AI assistant built by Ai2. Your knowledge cutoff is November 2025, and your "
    "model weights are available at https://huggingface.co/allenai."
)
ROWS_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source", pa.string()),
        ("offset", pa.int64()),
        ("length", pa.int32()),
        ("supervised", pa.int32()),
    ]
)
# With --final-turn-only-sources, rows.parquet also counts each document's masked history turns.
MASKED_SCHEMA = ROWS_SCHEMA.append(pa.field("history_turns_masked", pa.int32()))
TOKENIZER = PAD = None
FINAL_TURN_ONLY = frozenset()


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


# --- Tool conversion (prerender.py). MaxText's loader templates `messages` without `tools=`, so tool signatures
# go into the system message and structured tool calls become the text the template would print for them.


def tojson(x):
    # transformers' chat-template tojson: json.dumps, ensure_ascii=False, no sorting.
    return json.dumps(x, ensure_ascii=False)


def tool_instructions(tools):
    return (
        "# Tools\n\nYou have access to the following functions:\n\n<tools>"
        + "".join("\n" + tojson(t) for t in tools)
        + "\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
        "</parameter>\n</function>\n</tool_call>\n\n"
        "<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested "
        "within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, "
        "but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and "
        "do not tell the user about function calls\n"
        "</IMPORTANT>"
    )


def normalize_tools(tools):
    if tools is None or tools == "":
        return None
    if isinstance(tools, str):
        tools = json.loads(tools)
        if tools is None or tools == "":
            return None
    if isinstance(tools, dict):
        tools = [tools]
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise TypeError(f"tools must be a list of objects, got {type(tools).__name__}")
    return tools or None


def render_tool_call(call):
    if isinstance(call, str):  # already rendered, as in C18's parquet
        return call
    if isinstance(call, dict) and call.get("function") is not None:
        call = call["function"]
    args = call.get("arguments")
    if isinstance(args, str):  # a JSON string -> object, null -> {}
        args = json.loads(args)
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError("tool_calls[].function.arguments must decode to an object")
    out = "<tool_call>\n<function=" + call["name"] + ">\n"
    if args is not None:
        for k, v in args.items():
            out += "<parameter=" + k + ">\n" + (v if isinstance(v, str) else tojson(v)) + "\n</parameter>\n"
    return out + "</function>\n</tool_call>"


def template_messages(row):
    """The messages MaxText's loader would template; rows without `tools` or structured tool calls pass unchanged."""
    messages = row["messages"]
    tools = normalize_tools(row.get("tools"))
    if not tools and all(isinstance(c, str) for m in messages for c in m.get("tool_calls") or ()):
        return messages
    block = "\n\n" + tool_instructions(tools) if tools else ""
    out = []
    for m in messages:
        calls = m.get("tool_calls")
        out.append(
            {
                "role": m["role"],
                "content": m["content"] + block if m["role"] == "system" else m.get("content"),
                "reasoning_content": m.get("reasoning_content"),
                "tool_calls": [render_tool_call(c) for c in calls] if calls is not None else None,
            }
        )
    if tools and not any(m["role"] == "system" for m in out):
        out.insert(
            0, {"role": "system", "content": DEFAULT_SYSTEM + block, "reasoning_content": None, "tool_calls": None}
        )
    return out


# --- Labels: MaxText's SFT loader (input_pipeline_utils.py as C18 rendered with, sha256 09daf4ab...; Apache 2.0),
# its MAXTEXT_SFT_LABELS=prefix path only.


def extract_token_ids(tokens):
    if hasattr(tokens, "input_ids"):
        return tokens.input_ids
    if isinstance(tokens, dict) and "input_ids" in tokens:
        return tokens["input_ids"]
    if isinstance(tokens, list):
        return tokens
    raise ValueError(f"Can't extract token_ids from type {type(tokens)}")


def _assistant_span_is_clean(messages, message_idx, rendered, span_text):
    """Whether a derived assistant span covers its message's content, starts at it and stops before later messages."""
    content = messages[message_idx].get("content")
    if not content or content not in rendered:
        return True
    if content not in span_text or not span_text.lstrip().startswith(content):
        return False
    tail = span_text[span_text.index(content) + len(content) :]
    return not any(m.get("content") and m["content"] in tail for m in messages[message_idx + 1 :])


def _segments_from_spans(full_tokens, spans):
    """(token ids, is_prompt) runs covering `full_tokens`, with the token ranges in `spans` trained."""
    segments = []
    pos = 0
    for start, end in spans:
        start = max(start, pos)
        if start > pos:
            segments.append((list(full_tokens[pos:start]), True))
        if end > start:
            segments.append((list(full_tokens[start:end]), False))
        pos = max(pos, end)
    if pos < len(full_tokens):
        segments.append((list(full_tokens[pos:]), True))
    return segments


def split_conversation(tokenizer, conversation):
    """(token ids, is_prompt) segments covering the whole rendering of one conversation.

    Assistant turn i is trained from the end of the conversation before it rendered with the generation prompt to the
    end of the conversation through it. When every such prefix renders as a literal prefix of the whole, a token
    straddling the end of the generation prompt is trained too; otherwise spans come from token counts and each is
    checked against its message, and a span that does not line up leaves the whole conversation untrained.
    """
    if len(conversation) == 1 and conversation[0]["role"] == "document":
        ids = extract_token_ids(tokenizer(conversation[0]["content"], add_special_tokens=False))
        return [(list(ids) + [tokenizer.eos_token_id], False)]

    def n_tokens(messages, add_generation_prompt):
        return len(
            extract_token_ids(
                tokenizer.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=True)
            )
        )

    full_tokens = extract_token_ids(
        tokenizer.apply_chat_template(conversation, add_generation_prompt=False, tokenize=True)
    )
    rendered = tokenizer.apply_chat_template(conversation, add_generation_prompt=False, tokenize=False)
    assistant_indices = [idx for idx, message in enumerate(conversation) if message["role"] == "assistant"]
    prefix_stable = all(
        rendered.startswith(
            tokenizer.apply_chat_template(conversation[: idx + 1], add_generation_prompt=False, tokenize=False)
        )
        and (
            idx == 0
            or rendered.startswith(
                tokenizer.apply_chat_template(conversation[:idx], add_generation_prompt=True, tokenize=False)
            )
        )
        for idx in assistant_indices
    )
    spans = []
    for idx in assistant_indices:
        if idx == 0:
            start = 0
        elif prefix_stable:
            prompt_tokens = extract_token_ids(
                tokenizer.apply_chat_template(conversation[:idx], add_generation_prompt=True, tokenize=True)
            )
            start = next((i for i, (x, y) in enumerate(zip(full_tokens, prompt_tokens)) if x != y), len(prompt_tokens))
        else:
            start = n_tokens(conversation[:idx], True)
        end = min(n_tokens(conversation[: idx + 1], False), len(full_tokens))
        if (
            not prefix_stable
            and start < end
            and not _assistant_span_is_clean(
                conversation, idx, rendered, tokenizer.decode(full_tokens[start:end], skip_special_tokens=False)
            )
        ):
            print("Not training on a conversation whose assistant span does not match its content.", flush=True)
            return [(list(full_tokens), True)]
        spans.append((start, end))
    if not spans:
        return []
    return _segments_from_spans(full_tokens, spans)


# --- Render (render_control.py): each input file -> render/<stem>/{input_ids.i32, label_mask.u8, rows.parquet}.


def check_tokenizer(directory):
    for name, want in TOKENIZER_SHA256.items():
        path = directory / name
        got = sha256(path) if path.is_file() else "missing"
        if got != want:
            raise SystemExit(f"--tokenizer: {path} has sha256 {got}, not C18's {want}")


def init(tokenizer_dir, seq=C18_SEQ, final_turn_only_sources=()):
    global TOKENIZER, PAD, SEQ, FINAL_TURN_ONLY
    SEQ, FINAL_TURN_ONLY = seq, frozenset(final_turn_only_sources)
    check_tokenizer(tokenizer_dir)
    TOKENIZER = AutoTokenizer.from_pretrained(
        tokenizer_dir,
        add_bos_token=False,
        add_eos_token=False,
        legacy=False,
        extra_special_tokens={},
        local_files_only=True,
    )
    for token, want in SPECIAL_IDS.items():
        assert TOKENIZER.convert_tokens_to_ids(token) == want, token
    PAD = TOKENIZER.pad_token_id
    if PAD is None:
        PAD = TOKENIZER.unk_token_id if TOKENIZER.unk_token_id is not None else -1
    if (TOKENIZER.eos_token_id, PAD) != (EOS_ID, PAD_ID):
        raise SystemExit(
            f"--tokenizer: end-of-text and padding ids {TOKENIZER.eos_token_id}, {PAD}, not {EOS_ID}, {PAD_ID}"
        )


def trained_parts(is_prompt, final_turn_only):
    """Which segments carry loss: every completion segment, or only the last one when `final_turn_only`."""
    trained = [not prompt for prompt in is_prompt]
    if final_turn_only and any(trained):
        last = len(trained) - 1 - trained[::-1].index(True)
        trained = [index == last for index in range(len(trained))]
    return trained


def render_one(messages, final_turn_only=False):
    tokens, labels, uncapped, _ = render_counted(messages, final_turn_only)
    return tokens, labels, uncapped


def render_counted(messages, final_turn_only=False):
    """(tokens, labels, uncapped length, history turns masked): render_control.py's render_counted.

    With `final_turn_only`, only the last assistant turn is trained. The count is of earlier assistant turns the default
    render would train and this one does not, so not those the sequence cap cut off.
    """
    if messages and messages[0]["role"] == "assistant":
        raise ValueError("it opens with an assistant turn; start it with a system or user turn")
    for idx, message in enumerate(messages):
        if message["role"] == "system" and idx != 0:
            raise ValueError(f"System message found at index {idx}. System messages must be at index 0.")
    segments = split_conversation(TOKENIZER, list(messages))
    if not segments:  # MaxText's loader drops a chat with nothing to train
        raise ValueError("it has no assistant turn")
    is_prompt = [prompt for _, prompt in segments]
    if final_turn_only:
        # Prefix labels give one completion segment per assistant turn, so the last is the final turn. A conversation
        # whose spans failed MaxText's check has no completion segment and stays untrained either way.
        completions = sum(not prompt for prompt in is_prompt)
        assistants = sum(message["role"] == "assistant" for message in messages)
        if completions not in (0, assistants):
            raise ValueError(f"{completions} completion segments for {assistants} assistant turns")
    trained = trained_parts(is_prompt, final_turn_only)
    tokens = np.zeros(SEQ, dtype="<i4")
    labels = np.zeros(SEQ, dtype=np.uint8)
    pos = masked = 0
    uncapped = sum(len(part) for part, _ in segments)
    for (part, prompt), train in zip(segments, trained, strict=True):
        n = min(SEQ - pos, len(part))
        end = pos + n
        tokens[pos:end] = part[:n]
        if train:
            labels[pos:end] = tokens[pos:end] != PAD
        elif not prompt and (tokens[pos:end] != PAD).any():
            masked += 1  # a history turn the default render trains; not counted if the cap cut it off
        pos = end
        if pos == SEQ:
            break
    labels[0] = 0  # no loss across documents in a packed row
    assert pos, "a conversation rendered to no tokens"
    return tokens[:pos], labels[:pos], uncapped, masked


def render_file(job):
    source, root = job
    digest = sha256(source)
    complete = root / "COMPLETE.json"
    if complete.exists():
        done = json.loads(complete.read_text())
        if done["sha256"] != digest:
            raise SystemExit(
                f"{root} was rendered from other contents ({done['file']}); delete it or use another --output"
            )
        settings = (done.get("sequence_length", C18_SEQ), done.get("final_turn_only_sources", []))
        if settings != (SEQ, sorted(FINAL_TURN_ONLY)):
            raise SystemExit(
                f"{root} was rendered with --seq-len {settings[0]} and --final-turn-only-sources {settings[1]}, not "
                f"{SEQ} and {sorted(FINAL_TURN_ONLY)}; delete it or use another --output"
            )
        return done
    root.mkdir(parents=True, exist_ok=True)
    names = pq.read_schema(source).names
    columns = [c for c in ("id", "source", "messages", "tools") if c in names]
    ids_file, mask_file, rows_file = root / "input_ids.i32", root / "label_mask.u8", root / "rows.parquet"
    tokens = supervised = rows = truncated = masked_turns = 0
    final_rows = Counter()
    schema = MASKED_SCHEMA if FINAL_TURN_ONLY else ROWS_SCHEMA
    with ids_file.open("wb") as ids, mask_file.open("wb") as masks, pq.ParquetWriter(rows_file, schema) as meta:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=256, columns=columns):
            out = []
            for row in batch.to_pylist():
                name = source.stem if row.get("source") is None else str(row["source"])
                final_turn_only = name in FINAL_TURN_ONLY
                try:
                    values, mask, uncapped, masked = render_counted(template_messages(row), final_turn_only)
                except (ValueError, TypeError, KeyError) as error:
                    raise SystemExit(f"--data: {source} row {rows}: {error}") from error
                final_rows[name] += final_turn_only
                masked_turns += masked
                ids.write(values.tobytes())
                masks.write(mask.tobytes())
                loss = int(mask.sum())
                out.append(
                    {
                        "id": f"{source.name}:{rows}" if row.get("id") is None else str(row["id"]),
                        "source": name,
                        "offset": tokens,
                        "length": len(values),
                        "supervised": loss,
                        **({"history_turns_masked": masked} if FINAL_TURN_ONLY else {}),
                    }
                )
                rows += 1
                tokens += len(values)
                supervised += loss
                truncated += uncapped > len(values)
            meta.write_table(pa.Table.from_pylist(out, schema=schema))
    assert ids_file.stat().st_size == 4 * tokens and mask_file.stat().st_size == tokens
    done = {
        "file": str(source.resolve()),
        "sha256": digest,
        "rows": rows,
        "nonpadding": tokens,
        "supervised": supervised,
        "truncated": truncated,
        "input_sha256": sha256(ids_file),
        "mask_sha256": sha256(mask_file),
        "rows_sha256": sha256(rows_file),
    }
    if SEQ != C18_SEQ:
        done["sequence_length"] = SEQ
    if FINAL_TURN_ONLY:
        done["final_turn_only_sources"] = sorted(FINAL_TURN_ONLY)
        done["final_turn_only_rows"] = {name: n for name, n in sorted(final_rows.items()) if n}
        done["history_turns_masked"] = masked_turns
    temporary = complete.with_suffix(".tmp")
    temporary.write_text(json.dumps(done) + "\n")
    temporary.replace(complete)
    print(f"rendered {source.name}: {rows:,} documents, {tokens:,} tokens", flush=True)
    return done


# --- Pack (pack_layout_13082f4a.py and pack_c17.py).


@dataclass(frozen=True, slots=True)
class Doc:
    part: int
    offset: int
    length: int
    supervised: int


def load_documents(parts, workers):
    """Documents in input order, and memory maps of each part's tokens and labels, checked against COMPLETE.json."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 4 * len(parts) + 256
    if soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want if hard == resource.RLIM_INFINITY else min(want, hard), hard))
    docs, banks, checks = [], [], []
    for part, root in enumerate(parts):
        done = json.loads((root / "COMPLETE.json").read_text())
        if not done["rows"]:  # an empty file cannot be memory-mapped
            banks.append(None)
            continue
        ids = np.memmap(root / "input_ids.i32", mode="r", dtype="<i4")
        mask = np.memmap(root / "label_mask.u8", mode="r", dtype="u1")
        banks.append((ids, mask))
        checks += [(ids, done["input_sha256"]), (mask, done["mask_sha256"])]
        if sha256(root / "rows.parquet") != done["rows_sha256"]:
            raise SystemExit(f"{root}/rows.parquet differs from its COMPLETE.json; delete the part and rerun")
        meta = pq.read_table(root / "rows.parquet", columns=["offset", "length", "supervised"])
        assert len(meta) == done["rows"], root
        docs.extend(Doc(part, r["offset"], r["length"], r["supervised"]) for r in meta.to_pylist())

    def digest(check):
        return hashlib.sha256(memoryview(check[0]).cast("B")).hexdigest() == check[1]

    with ThreadPoolExecutor(workers) as pool:
        if not all(pool.map(digest, checks)):
            raise SystemExit("render/ differs from its COMPLETE.json; delete the part and rerun")
    return docs, banks


def epoch_order(docs, epoch, seed):
    order = list(docs)
    if epoch > 1:
        random.Random(f"{seed}-epoch{epoch}").shuffle(order)
    return order


def rows_for(tokens, seq=None):
    """The fewest rows, a multiple of 16, whose 98% holds `tokens`."""
    seq = SEQ if seq is None else seq
    rows = math.ceil(tokens * 100 / (98 * seq))
    return math.ceil(rows / ROWS_PER_FILE) * ROWS_PER_FILE


def best_fit(lengths, seq=None):
    """Best-fit decreasing over whole documents: one list of document indices per row."""
    seq = SEQ if seq is None else seq
    ranked = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    bins = []
    available = 0  # bit c is set when some row has exactly c tokens free
    capacities = defaultdict(list)
    for index in ranked:
        n = lengths[index]
        assert 0 < n <= seq
        fits = available >> n
        if fits:
            capacity = n + (fits & -fits).bit_length() - 1
            bucket = capacities[capacity]
            position = bucket.pop()
            if not bucket:
                available &= ~(1 << capacity)
        else:
            position = len(bins)
            capacity = seq
            bins.append([])
        bins[position].append(index)
        remainder = capacity - n
        if remainder:
            capacities[remainder].append(position)
            available |= 1 << remainder
    return bins


def layout(docs, seed, seq=None):
    """Rows of document indices for one epoch, in training order.

    As many rows as hold the tokens at 98%, rounded up to a file, or as best-fit needs if that is more. (C18's packer
    grew the count 16 rows at a time from the first until best-fit fitted, so the two agree wherever it succeeded.)
    With too few documents to split into the 98% count, the most whole files they can fill. Rows are then split, one
    document at a time from a seeded choice of multi-document rows, to reach the count, and shuffled with the same
    seed.
    """
    lengths = [d.length for d in docs]
    bins = best_fit(lengths, seq)
    target = min(rows_for(sum(lengths), seq), len(lengths) // ROWS_PER_FILE * ROWS_PER_FILE)
    total_rows = max(target, math.ceil(len(bins) / ROWS_PER_FILE) * ROWS_PER_FILE)
    if len(lengths) < total_rows:
        raise SystemExit(f"{len(lengths)} documents cannot fill {total_rows} rows; a stream needs at least that many")
    rng = random.Random(seed)
    splittable = [i for i, item in enumerate(bins) if len(item) > 1]
    rng.shuffle(splittable)
    splittable = deque(splittable)
    while len(bins) < total_rows:
        index = splittable.pop()
        bucket = bins[index]
        bins.append([bucket.pop()])
        if len(bucket) > 1:
            splittable.appendleft(index)
    for item in bins:
        item.sort()
    rng.shuffle(bins)
    return bins


def subset(docs, rows, seq):
    """The documents epoch 1 at `seq` tokens a row puts in its first `rows` rows, in input order, and their indices."""
    cut = [Doc(d.part, d.offset, min(d.length, seq), d.supervised) for d in docs]
    bins = layout(epoch_order(cut, 1, None), seed=0, seq=seq)
    if rows > len(bins):
        raise SystemExit(f"--subset-rows {rows}: epoch 1 at {seq:,} tokens a row has only {len(bins):,} rows")
    keep = sorted(i for row in bins[:rows] for i in row)
    return [docs[i] for i in keep], keep, sum(cut[i].length for i in keep)


def write_file(path, rows, docs, banks):
    ids = np.zeros((ROWS_PER_FILE, SEQ), dtype="<i4")
    mask = np.zeros_like(ids, dtype=bool)
    lengths, offsets = [], [0]
    for r, row in enumerate(rows):
        pos = 0
        for i in row:
            doc = docs[i]
            doc_ids, doc_mask = banks[doc.part]
            end = pos + doc.length
            ids[r, pos:end] = doc_ids[doc.offset : doc.offset + doc.length]
            mask[r, pos:end] = doc_mask[doc.offset : doc.offset + doc.length]
            assert not mask[r, pos]
            lengths.append(doc.length)
            pos = end
        offsets.append(len(lengths))
    arrays = {
        "input_ids": ids,
        "label_mask": mask,
        "doc_lens_flat": np.array(lengths, dtype="<i4"),
        "doc_lens_offsets": np.array(offsets, dtype="<i4"),
    }
    if not path.exists():
        temporary = path.with_suffix(".working.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    with np.load(path, allow_pickle=False) as written:
        for key, value in arrays.items():
            if not np.array_equal(written[key], value):
                raise SystemExit(
                    f"{path} is not what these arguments write ({key} differs): use another --output, or delete "
                    f"{path.parent} to rewrite it"
                )
    return path, sha256(path)


# --- Command.


def lossy_structs(schema):
    """Whether `tools` or a tool call's `arguments` is an Arrow struct, which reads keys a row lacks back as nulls."""
    tools = schema.field("tools").type if "tools" in schema.names else pa.null()
    if not (pa.types.is_null(tools) or pa.types.is_string(tools) or pa.types.is_large_string(tools)):
        return True
    stack = [schema.field("messages").type]
    while stack:
        t = stack.pop()
        if pa.types.is_list(t) or pa.types.is_large_list(t):
            stack.append(t.value_type)
        elif pa.types.is_struct(t):
            for field in t:
                if field.name == "arguments" and pa.types.is_struct(field.type):
                    return True
                stack.append(field.type)
    return False


def row_sources(path):
    """The `source` names render_file gives this file's rows: the column's value, or the file's stem without one."""
    if "source" not in pq.read_schema(path).names:
        return {path.stem} if pq.read_metadata(path).num_rows else set()
    return {path.stem if v is None else str(v) for v in pq.read_table(path, columns=["source"]).column(0).to_pylist()}


def inputs(patterns):
    files = []
    for pattern in patterns:
        path = Path(pattern)
        found = sorted(path.glob("*.parquet")) if path.is_dir() else sorted(Path(p) for p in glob.glob(pattern))
        if not found:
            raise SystemExit(f"--data {pattern}: no parquet files")
        files += found
    stems = [f.stem for f in files]
    if len(set(stems)) != len(stems):
        raise SystemExit("--data: two input files share a name; render/ keys files by name")
    for f in files:
        schema = pq.read_schema(f)
        if "messages" not in schema.names:
            raise SystemExit(f"--data: {f} has no `messages` column")
        if lossy_structs(schema):
            raise SystemExit(
                f"--data: {f}: store `tools` and tool-call `arguments` as JSON strings, not Arrow structs"
            )
    return files


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", action="append", required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", default="h269-c18")
    p.add_argument("--seq-len", type=int, default=C18_SEQ)
    p.add_argument("--final-turn-only-sources", default="")
    p.add_argument("--subset-rows", type=int)
    p.add_argument("--subset-seq", type=int, default=C18_SEQ)
    p.add_argument("--pack-seed", type=int, default=0)
    p.add_argument(
        "--workers",
        type=int,
        default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    )
    args = p.parse_args(argv)
    if args.epochs < 1 or args.workers < 1:
        raise SystemExit("--epochs and --workers must be at least 1")
    if args.seq_len < 1 or args.pack_seed < 0:
        raise SystemExit("--seq-len must be positive and --pack-seed at least 0")
    if args.subset_rows is not None and not (args.subset_rows >= 1 and 1 <= args.subset_seq <= args.seq_len):
        raise SystemExit("--subset-rows must be at least 1, and --subset-seq between 1 and --seq-len")
    global SEQ
    SEQ = args.seq_len
    files = inputs(args.data)
    check_tokenizer(args.tokenizer)
    final_turn_only = sorted({s.strip() for s in args.final_turn_only_sources.split(",") if s.strip()})
    if final_turn_only:  # before hours of rendering: every name must match some row
        names = set().union(*(row_sources(f) for f in files))
        if missing := [name for name in final_turn_only if name not in names]:
            raise SystemExit(f"--final-turn-only-sources: no row has source {', '.join(missing)}")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("w")  # held until exit: two runs must not share render/ or steps/
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{args.output} is in use by another prepare.py") from None
    if (args.output / "MANIFEST.json").exists():
        raise SystemExit(f"{args.output}/MANIFEST.json exists: that stream is finished")
    render = args.output / "render"
    jobs = [(f, render / f.stem) for f in files]
    settings = (args.tokenizer, SEQ, final_turn_only)
    if args.workers == 1:
        init(*settings)
        rendered = [render_file(job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.workers, initializer=init, initargs=settings) as pool:
            rendered = list(pool.map(render_file, jobs))
    final_rows = Counter()
    for r in rendered:
        final_rows.update(r.get("final_turn_only_rows", {}))

    docs, banks = load_documents([root for _, root in jobs], args.workers)
    if not docs:
        raise SystemExit("--data holds no documents")
    masked = None
    if final_turn_only:  # each document's masked history turns, in the order of docs
        masked = []
        for _, root in jobs:  # load_documents skips empty parts, whose rows.parquet holds nothing
            masked += pq.read_table(root / "rows.parquet", columns=["history_turns_masked"]).column(0).to_pylist()
        assert len(masked) == len(docs)
    chosen = None
    if args.subset_rows is not None:
        docs, keep, cut_tokens = subset(docs, args.subset_rows, args.subset_seq)
        if masked is not None:
            masked = [masked[i] for i in keep]
        chosen = {
            "rows": args.subset_rows,
            "sequence_length": args.subset_seq,
            "documents": len(docs),
            "nonpadding_at_subset_seq": cut_tokens,
            "document_indices_sha256": hashlib.sha256(np.array(keep, dtype="<i8").tobytes()).hexdigest(),
        }
        print(
            f"subset: the first {args.subset_rows:,} rows at {args.subset_seq:,} tokens hold {len(docs):,} "
            f"documents, {cut_tokens:,} tokens at that length",
            flush=True,
        )
    tokens, supervised = sum(d.length for d in docs), sum(d.supervised for d in docs)
    untrained = sum(d.supervised == 0 for d in docs)  # a span MaxText's check rejected, or answers cut at --seq-len
    print(f"{len(docs):,} documents, {tokens:,} tokens, {supervised:,} trained; {untrained:,} untrained", flush=True)
    if not supervised:
        raise SystemExit(f"--data trains no token: every assistant turn was masked or cut at {SEQ:,} tokens")
    steps = args.output / "steps"
    steps.mkdir(parents=True, exist_ok=True)
    layouts = []
    for epoch in range(1, args.epochs + 1):  # every epoch's rows before any file, so unequal epochs fail at once
        order = epoch_order(docs, epoch, args.seed)
        layouts.append((order, layout(order, seed=epoch - 1 + args.pack_seed)))
    per_epoch = {f"E{epoch}": len(bins) // ROWS_PER_FILE for epoch, (_, bins) in enumerate(layouts, 1)}
    if len(set(per_epoch.values())) != 1:
        raise SystemExit(f"epochs pack to different file counts {per_epoch}; train.sh needs equal epochs")
    sums = []
    for epoch, (order, bins) in enumerate(layouts, 1):
        first = len(sums) + 1

        def write(k, order=order, bins=bins, first=first):
            rows = bins[k * ROWS_PER_FILE : (k + 1) * ROWS_PER_FILE]
            return write_file(steps / f"step{first + k:05d}.npz", rows, order, banks)

        with ThreadPoolExecutor(args.workers) as pool:
            sums += pool.map(write, range(len(bins) // ROWS_PER_FILE))
        print(f"epoch {epoch}: {len(bins) // ROWS_PER_FILE:,} files from step{first:05d}.npz", flush=True)

    (args.output / "SHA256SUMS").write_text("".join(f"{digest}  steps/{path.name}\n" for path, digest in sums))
    manifest = {
        "files": len(sums),
        "rows": len(sums) * ROWS_PER_FILE,
        "epochs": per_epoch,
        "sequence_length": SEQ,
        "documents_per_epoch": len(docs),
        "nonpadding_per_epoch": tokens,
        "supervised_per_epoch": supervised,
        "untrained_per_epoch": untrained,
        "truncated_per_epoch": sum(r["truncated"] for r in rendered),
        "seed": args.seed,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "sha256sums_sha256": sha256(args.output / "SHA256SUMS"),
        "inputs": [{k: r[k] for k in ("file", "rows", "nonpadding", "supervised", "truncated")} for r in rendered],
    }
    if args.pack_seed:
        manifest["pack_seed"] = args.pack_seed
    if final_turn_only:
        manifest["final_turn_only_sources"] = final_turn_only
        manifest["final_turn_only_rows_rendered"] = dict(sorted(final_rows.items()))
        manifest["history_turns_masked_per_epoch"] = sum(masked)
    if chosen:
        manifest["subset"] = chosen
        # Truncation is counted per input file, before the subset; the stream's own count is not known here.
        manifest["truncated_in_inputs"] = manifest.pop("truncated_per_epoch")
    temporary = args.output / "MANIFEST.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=1) + "\n")
    temporary.replace(args.output / "MANIFEST.json")
    print(json.dumps({k: v for k, v in manifest.items() if k != "inputs"}), flush=True)


if __name__ == "__main__":
    main()
