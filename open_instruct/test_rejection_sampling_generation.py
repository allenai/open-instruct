import asyncio
import importlib
import sys
import types

import httpx
import pytest
from openai import APIConnectionError, NotFoundError, RateLimitError


def _load_generation_module():
    # generation.py imports the vLLM/dataset stack at module level; stub the parts
    # LLMProcessor does not use so this CPU test runs without them, then restore.
    stubs = {
        "vllm": {"LLM": object, "SamplingParams": object},
        "transformers": {"AutoTokenizer": object},
        "open_instruct.dataset_processor": {
            "INPUT_IDS_PROMPT_KEY": "input_ids",
            "DatasetConfig": object,
            "SFTDatasetProcessor": object,
        },
        "open_instruct.utils": {
            "ArgumentParserPlus": object,
            "combine_dataset": lambda *args, **kwargs: None,
            "parse_dataset_mixer_list": lambda *args, **kwargs: None,
        },
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        for attr, value in attrs.items():
            setattr(module, attr, value)
        sys.modules[name] = module
    try:
        sys.modules.pop("open_instruct.rejection_sampling.generation", None)
        return importlib.import_module("open_instruct.rejection_sampling.generation")
    finally:
        sys.modules.pop("open_instruct.rejection_sampling.generation", None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


generation = _load_generation_module()


def _status_error(error_cls, status_code):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(status_code, request=request, json={"error": {"message": "boom"}})
    return error_cls("boom", response=response, body=None)


class _FakeCompletions:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        message = types.SimpleNamespace(content="ok")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


def _process(errors, monkeypatch):
    async def no_sleep(seconds):
        return None

    monkeypatch.setattr(generation.asyncio, "sleep", no_sleep)
    processor = generation.LLMProcessor.__new__(generation.LLMProcessor)
    processor.config = generation.LLMGenerationConfig(model="gpt-4")
    fake = _FakeCompletions(errors)
    processor.async_client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    args = generation.Args(dataset_mixer_list=[], mode="generation", skill="chat")
    result = asyncio.run(processor.process_text("hi", 0, asyncio.Semaphore(1), args, generation.GenerationArgs()))
    return result, fake.calls


def test_nonretryable_status_error_fails_fast(monkeypatch):
    # A retired model name returns 404 on every attempt; retrying hangs the run.
    with pytest.raises(NotFoundError):
        _process([_status_error(NotFoundError, 404)] * 3, monkeypatch)


def test_rate_limit_is_retried(monkeypatch):
    result, calls = _process([_status_error(RateLimitError, 429)], monkeypatch)
    assert result == ["ok"]
    assert calls == 2


def test_connection_error_is_retried(monkeypatch):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    result, calls = _process([APIConnectionError(request=request)], monkeypatch)
    assert result == ["ok"]
    assert calls == 2
