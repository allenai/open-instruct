"""Tests for render_control's final-turn-only labels, with a stand-in for the pinned MaxText renderer."""

import json
import os
import sys

import pyarrow as pa
import pytest
from pyarrow import parquet as pq

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import render_control as rc  # noqa: E402

PART = 3  # Tokens per rendered part in the stand-in renderer.


def fake_render(example, tokenizer, column):
    """One part per message, assistant parts trained, as prefix labels give for plain chat."""
    messages = example[column]
    parts = [[10 * (i + 1) + k for k in range(PART)] for i in range(len(messages))]
    return {"messages": parts, "is_prompt": [m["role"] != "assistant" for m in messages]}


def chat(turns):
    messages = []
    for i in range(turns):
        messages += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    return messages


@pytest.fixture
def renderer(monkeypatch):
    monkeypatch.setattr(rc, "RENDER", fake_render)
    monkeypatch.setattr(rc, "TOKENIZER", None)
    monkeypatch.setattr(rc, "PAD", -1)

    def configure(sources=()):
        monkeypatch.setattr(rc, "FINAL_TURN_ONLY", frozenset(sources))

    configure()
    return configure


def test_trained_parts():
    is_prompt = [True, False, True, False, True, False, True]
    assert rc.trained_parts(is_prompt, False) == [False, True, False, True, False, True, False]
    assert rc.trained_parts(is_prompt, True) == [False, False, False, False, False, True, False]
    assert rc.trained_parts([True, True], True) == [False, False]


def test_final_turn_only_masks_history_and_keeps_tokens(renderer):
    row = {"id": "r", "source": "Wildchat", "messages": chat(3)}
    tokens_all, labels_all, _ = rc.render_one(row)
    renderer({"Wildchat"})
    tokens_last, labels_last, _ = rc.render_one(row)
    assert (tokens_all == tokens_last).all()
    trained = [i // PART for i in range(len(labels_last)) if labels_last[i]]
    assert set(trained) == {5}  # Only the last assistant part (message 5 of 0-5).
    assert set(i // PART for i in range(len(labels_all)) if labels_all[i]) == {1, 3, 5}
    assert not (labels_last & ~labels_all).any()  # Labels only shrink.


def test_other_sources_unchanged(renderer):
    row = {"id": "r", "source": "Toucan", "messages": chat(3)}
    tokens_before, labels_before, _ = rc.render_one(row)
    renderer({"Wildchat"})
    tokens_after, labels_after, _ = rc.render_one(row)
    assert (tokens_before == tokens_after).all() and (labels_before == labels_after).all()


def test_part_count_mismatch_raises(renderer, monkeypatch):
    def merged(example, tokenizer, column):  # Two assistant turns rendered as one trained part.
        return {"messages": [[1, 2], [3, 4], [5, 6]], "is_prompt": [True, False, True]}

    renderer({"Wildchat"})
    monkeypatch.setattr(rc, "RENDER", merged)
    with pytest.raises(ValueError):
        rc.render_one({"id": "r", "source": "Wildchat", "messages": chat(2)})


@pytest.mark.parametrize(("seq", "masked"), [(PART, 0), (PART + 1, 1), (100, 2)])
def test_masked_count_skips_turns_cut_by_the_cap(renderer, monkeypatch, seq, masked):
    monkeypatch.setattr(rc, "SEQ", seq)
    renderer({"Wildchat"})
    assert rc.render_counted({"id": "r", "source": "Wildchat", "messages": chat(3)})[3] == masked


def write_shard(path):
    rows = [
        {"id": "a", "source": "Wildchat", "messages": chat(3)},
        {"id": "b", "source": "Toucan", "messages": chat(2)},
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    for name in ("default", "masked", "out"):  # main() creates the output folder before rendering.
        (path.parent / name).mkdir()


def test_receipt_default_unchanged_and_final_turn_recorded(renderer, tmp_path):
    source = tmp_path / "train-00000.parquet"
    write_shard(source)
    default = rc.render_shard((source, tmp_path / "default"))
    assert "final_turn_only_sources" not in default and "history_turns_masked" not in default
    renderer({"Wildchat"})
    masked = rc.render_shard((source, tmp_path / "masked"))
    assert masked["final_turn_only_sources"] == ["Wildchat"]
    assert masked["history_turns_masked"] == 2
    assert masked["input_sha256"] == default["input_sha256"]
    assert masked["supervised"] == default["supervised"] - 2 * PART
    assert json.loads((tmp_path / "masked" / source.stem / "COMPLETE.json").read_text()) == masked


def test_finished_shard_not_reused_with_other_sources(renderer, tmp_path):
    source = tmp_path / "train-00000.parquet"
    write_shard(source)
    rc.render_shard((source, tmp_path / "out"))
    renderer({"Wildchat"})
    with pytest.raises(RuntimeError):
        rc.render_shard((source, tmp_path / "out"))


def test_unknown_sources(tmp_path):
    source = tmp_path / "train-00000.parquet"
    write_shard(source)
    assert rc.unknown_sources([source], ["Wildchat", "WildChat", "Toucan"]) == ["WildChat"]
