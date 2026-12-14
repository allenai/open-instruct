"""Render the frozen C16 message shards with the pinned Small TPU SFT template.

Every assistant turn is trained by default. `--final-turn-only-sources` names sources whose rows train only their
last assistant turn; earlier assistant turns stay in the sequence as untrained context. Use it for chat sources whose
history turns carry no reasoning: trained, they render as an empty think block and teach the model to skip reasoning
(https://github.com/allenai/open-instruct/issues/2357). Token ids are the same either way; only labels change.

The exact file the C16-C18 builds ran (sha256 7c4da7fc...) is this path at commit aa0a2ebca. Later edits add only the
opt-in path above; with no flag the render and its receipts are unchanged.
"""
import argparse
from collections.abc import Mapping
import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
from pyarrow import parquet as pq
from transformers import AutoTokenizer

SEQ = 65_536
INPUT_UTILS_SHA256 = "09daf4abc6532d0b64c13f4b30030de0856ce2696dec01da2b0bb52d34e20533"
TOKENIZER_SHA256 = "799d80b76c4c6770c13b5958f4ec2550cb4c640c7004c1bd6a190fd37646efc1"
TEMPLATE_SHA256 = "131eee0286746cb61d4008ca04bb947c97e9a692b2922b54c25aa7a9d5f5e13a"
SCHEMA = pa.schema([("id", pa.string()), ("source", pa.string()), ("offset", pa.int64()), ("length", pa.int32()),
                    ("supervised", pa.int32()), ("prompt_sha256", pa.string()),
                    ("tool_call_loss", pa.int32()), ("tool_result_masked", pa.int32()),
                    ("tool_result_loss", pa.int32()), ("tool_attribution_unresolved", pa.bool_())])
TOKENIZER, RENDER, PAD = None, None, None
FINAL_TURN_ONLY = frozenset()
ROLE = re.compile(r"<\|im_start\|>(system|user|assistant|environment|tool)\n")
PR = re.compile(r"<pr_description>(.*?)</pr_description>", re.S | re.I)
TERMINAL = re.compile(r"Task Description:\s*(.*?)(?:\n\s*Current terminal state:|\Z)", re.S)


def sha(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def init(template_path, tokenizer_path, final_turn_only_sources=()):
    global TOKENIZER, RENDER, PAD, FINAL_TURN_ONLY
    FINAL_TURN_ONLY = frozenset(final_turn_only_sources)
    assert sha(template_path) == INPUT_UTILS_SHA256
    assert sha(tokenizer_path / "tokenizer.json") == TOKENIZER_SHA256
    assert sha(tokenizer_path / "chat_template.jinja") == TEMPLATE_SHA256
    os.environ["MAXTEXT_SFT_LABELS"] = "prefix"
    names = {"extract_token_ids", "_assistant_span_is_clean", "_segments_from_spans",
             "_split_conversation_into_segments", "apply_chat_template"}
    functions = [n for n in ast.parse(template_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in functions} == names
    namespace = {"os": os, "np": np, "INPUT_TOKENS_KEY": "input_ids",
                 "max_logging": type("Log", (), {"log": print}), "Mapping": Mapping}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(template_path), "exec"), namespace)
    RENDER = namespace["apply_chat_template"]
    TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_path, add_bos_token=False, add_eos_token=False,
                                              legacy=False, extra_special_tokens={}, local_files_only=True)
    assert TOKENIZER.convert_tokens_to_ids("<think>") == 100256
    assert TOKENIZER.convert_tokens_to_ids("</think>") == 100266
    PAD = TOKENIZER.pad_token_id
    if PAD is None:
        PAD = TOKENIZER.unk_token_id if TOKENIZER.unk_token_id is not None else -1


def prompt_hash(messages):
    prompt = next((m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str)), None)
    if prompt is None:
        return None
    match = PR.search(prompt) or TERMINAL.search(prompt)
    normalized = " ".join((match.group(1) if match else prompt).lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def trained_parts(is_prompt, final_turn_only):
    """Which rendered parts carry loss: every completion part, or only the last one when `final_turn_only`."""
    trained = [not prompt for prompt in is_prompt]
    if final_turn_only and any(trained):
        last = len(trained) - 1 - trained[::-1].index(True)
        trained = [index == last for index in range(len(trained))]
    return trained


def render_one(row):
    tokens, labels, uncapped, _ = render_counted(row)
    return tokens, labels, uncapped


def render_counted(row):
    """render_one, plus the number of history turns that would carry loss by default and are masked here."""
    messages = row["messages"]
    payload = RENDER({"messages": messages}, TOKENIZER, "messages")
    final_turn_only = row["source"] in FINAL_TURN_ONLY
    trained = trained_parts(payload["is_prompt"], final_turn_only)
    if final_turn_only:
        # Prefix labels give one completion part per assistant turn, so the last part is the final turn. A row
        # whose spans failed the template's check has no completion part and stays untrained either way.
        completions = sum(not prompt for prompt in payload["is_prompt"])
        assistants = sum(message["role"] == "assistant" for message in messages)
        if completions not in (0, assistants):
            raise ValueError(f"{row['id']} ({row['source']}): {completions} completion parts, {assistants} assistant turns")
    tokens = np.zeros(SEQ, dtype="<i4")
    labels = np.zeros(SEQ, dtype=np.uint8)
    pos = masked = 0
    uncapped = sum(map(len, payload["messages"]))
    for part, prompt, train in zip(payload["messages"], payload["is_prompt"], trained, strict=True):
        n = min(SEQ - pos, len(part))
        end = pos + n
        tokens[pos:end] = part[:n]
        if train:
            labels[pos:end] = tokens[pos:end] != PAD
        elif not prompt and (tokens[pos:end] != PAD).any():
            masked += 1  # A history turn the default render trains; not counted if the cap cut it off.
        pos = end
        if pos == SEQ:
            break
    labels[0] = 0  # No cross-document loss in the prepacked reader.
    assert pos, (row["id"], row["source"])
    return tokens[:pos], labels[:pos], uncapped, masked


def audit_tools(messages, tokens, labels):
    if not any(message.get("tool_calls") or message["role"] == "tool" for message in messages):
        return 0, 0, 0, False
    rendered = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    encoded = TOKENIZER(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if not np.array_equal(np.asarray(encoded["input_ids"][:len(tokens)], dtype="<i4"), tokens):
        return 0, 0, 0, True
    offsets = np.asarray(encoded["offset_mapping"][:len(tokens)])
    role_spans = list(ROLE.finditer(rendered))
    expected = ["environment" if m["role"] == "tool" else m["role"] for m in messages]
    actual = ["environment" if role.group(1) == "tool" else role.group(1) for role in role_spans]
    if actual == ["system", *expected] and expected and expected[0] != "system":
        role_spans.pop(0)
        actual.pop(0)
    if actual != expected:
        return 0, 0, 0, True

    def covered(left, right):
        return (offsets[:, 1] > left) & (offsets[:, 0] < right) & (offsets[:, 1] > offsets[:, 0])

    call_loss = masked = unexpected = 0
    for idx, (message, span) in enumerate(zip(messages, role_spans, strict=True)):
        end = role_spans[idx + 1].start() if idx + 1 < len(role_spans) else len(rendered)
        if message["role"] == "tool":
            scope = covered(span.start(), end)
            trained = int(labels[scope].sum())
            unexpected += trained
            masked += int(scope.sum()) - trained
        if message["role"] == "assistant":
            cursor = end
            for call in reversed(message.get("tool_calls") or []):
                if not isinstance(call, str):
                    return call_loss, masked, unexpected, True
                start = rendered.rfind(call, span.end(), cursor)
                if start < 0:
                    return call_loss, masked, unexpected, True
                call_loss += int(labels[covered(start, start + len(call))].sum())
                cursor = start
    return call_loss, masked, unexpected, False


def render_shard(job):
    source, output = job
    root = output / source.stem
    manifest = root / "COMPLETE.json"
    if manifest.exists():
        done = json.loads(manifest.read_text())
        # A finished shard is reused only if it was rendered with the same final-turn-only sources.
        if done.get("final_turn_only_sources", []) != sorted(FINAL_TURN_ONLY):
            raise RuntimeError(f"{manifest} was rendered with other final-turn-only sources than {sorted(FINAL_TURN_ONLY)}")
        return done
    root.mkdir(exist_ok=True)
    ids_file = root / "input_ids.i32"
    mask_file = root / "label_mask.u8"
    rows_file = root / "rows.parquet"
    token_count = supervised = row_count = truncated = history_turns_masked = 0
    with ids_file.open("wb") as ids, mask_file.open("wb") as masks, pq.ParquetWriter(rows_file, SCHEMA) as meta:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=256, columns=["id", "source", "messages"]):
            output_rows = []
            for row in batch.to_pylist():
                values, mask, raw_length, masked_turns = render_counted(row)
                ids.write(values.tobytes())
                masks.write(mask.tobytes())
                loss = int(mask.sum())
                call_loss, tool_masked, tool_loss, unresolved = audit_tools(row["messages"], values, mask)
                output_rows.append({"id": row["id"], "source": row["source"], "offset": token_count, "length": len(values),
                                    "supervised": loss, "prompt_sha256": prompt_hash(row["messages"]),
                                    "tool_call_loss": call_loss, "tool_result_masked": tool_masked,
                                    "tool_result_loss": tool_loss, "tool_attribution_unresolved": unresolved})
                row_count += 1
                token_count += len(values)
                supervised += loss
                truncated += raw_length > len(values)
                history_turns_masked += masked_turns
            meta.write_table(pa.Table.from_pylist(output_rows, schema=SCHEMA))
    assert ids_file.stat().st_size == token_count * 4 and mask_file.stat().st_size == token_count
    doc = {"shard": source.name, "rows": row_count, "nonpadding": token_count,
           "supervised": supervised, "truncated": truncated, "rows_sha256": sha(rows_file),
           "input_sha256": sha(ids_file), "mask_sha256": sha(mask_file)}
    if FINAL_TURN_ONLY:  # The default render's receipt stays byte-identical to the C16-C18 builds'.
        doc["final_turn_only_sources"] = sorted(FINAL_TURN_ONLY)
        doc["history_turns_masked"] = history_turns_masked
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(doc) + "\n")
    temporary.replace(manifest)
    return doc


def unknown_sources(shards, names):
    """Names that match no row's `source` in the shards: a misspelt name would leave that source's labels unchanged."""
    present = set()
    for shard in shards:
        present.update(pq.read_table(shard, columns=["source"])["source"].unique().to_pylist())
    return sorted(set(names) - present)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stream", "template-source", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--first-shard", type=int, default=0)
    parser.add_argument("--stop-shard", type=int, default=320)
    parser.add_argument("--final-turn-only-sources", default="",
                        help="Comma-separated `source` values whose rows train only their last assistant turn.")
    args = parser.parse_args()
    final_turn_only = sorted({s.strip() for s in args.final_turn_only_sources.split(",") if s.strip()})
    stream = sorted(args.stream.glob("*.parquet"))
    declared = json.loads((args.stream / "MANIFEST.json").read_text())
    assert [p.name for p in stream] == sorted(declared["sha256"]) and len(stream) == 512
    paths = [(source, args.output) for source in stream[args.first_shard:args.stop_shard]]
    assert len(paths) == args.stop_shard - args.first_shard
    if final_turn_only and (unknown := unknown_sources([source for source, _ in paths], final_turn_only)):
        raise SystemExit(f"--final-turn-only-sources not found in shards {args.first_shard}-{args.stop_shard}: {unknown}")
    args.output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init,
                             initargs=(args.template_source, args.tokenizer, final_turn_only)) as pool:
        for result in pool.map(render_shard, paths):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
