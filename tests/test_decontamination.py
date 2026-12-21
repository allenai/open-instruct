import sys
from importlib import util
from pathlib import Path
from unittest import mock

import pytest


@pytest.fixture
def search():
    path = Path(__file__).resolve().parents[1] / "decontamination" / "search.py"
    spec = util.spec_from_file_location("search", path)
    module = util.module_from_spec(spec)
    dependencies = ("spacy", "elasticsearch", "open_instruct.utils", "datasets", "transformers")
    with mock.patch.dict(sys.modules, {name: mock.Mock() for name in dependencies}):
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mode", [["--ngram_size", "3"], ["--index_type", "vector"]])
def test_decontamination_requires_threshold_for_scored_matches(search, mode, monkeypatch, tmp_path, capsys):
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["search.py", "--output_dir", str(output), "--decontaminate", *mode])
    with pytest.raises(SystemExit) as error:
        search.main()
    assert error.value.code == 2
    assert "requires --match_threshold" in capsys.readouterr().err
    assert not output.exists()


def test_repeated_ngram_covers_all_occurrences(search):
    search.SPACY_MODEL = pytest.importorskip("spacy").blank("en")
    assert search.get_ngram_mapping("yes or no yes or no", 3)["yes or no"] == set(range(6))
    assert search.get_ngram_mapping("yes yes yes", 2)["yes yes"] == {0, 1, 2}
