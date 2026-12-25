"""Tests for the shared frozen encoder client."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from src.reasoning.utils.encoding import (
    EncodingConfig,
    ResponseFeatureEncoder,
)


def sample(tokens, response_length):
    return SimpleNamespace(tokens=tokens, response_length=response_length)


def test_sequence_payload_uses_response_boundary_without_reordering():
    samples = [sample([1, 2, 3], 2), sample([4, 5, 6, 7], 1)]
    assert ResponseFeatureEncoder._sequences(samples) == [
        {"input_ids": [1, 2, 3], "prompt_length": 1},
        {"input_ids": [4, 5, 6, 7], "prompt_length": 3},
    ]


@pytest.mark.parametrize(
    "bad_sample",
    [
        SimpleNamespace(tokens=None, response_length=1),
        SimpleNamespace(tokens=[], response_length=0),
        SimpleNamespace(tokens=[1], response_length=-1),
        SimpleNamespace(tokens=[1], response_length=2),
    ],
)
def test_rejects_invalid_sample_boundaries(bad_sample):
    with pytest.raises(ValueError):
        ResponseFeatureEncoder._sequences([bad_sample])


def test_chunking_preserves_order_and_obeys_sample_and_token_limits(monkeypatch):
    encoder = ResponseFeatureEncoder(
        EncodingConfig(
            server_url="http://encoder",
            max_samples_per_request=2,
            max_tokens_per_request=5,
        )
    )
    calls = []

    async def fake_encode_chunk(sequences):
        calls.append(sequences)
        return [[float(sequence["input_ids"][0])] for sequence in sequences]

    monkeypatch.setattr(encoder, "_encode_chunk", fake_encode_chunk)
    samples = [
        sample([1, 1], 1),
        sample([2, 2, 2], 1),
        sample([3, 3, 3, 3], 2),
        sample([4], 1),
    ]
    result = asyncio.run(encoder.encode_samples(samples))
    asyncio.run(encoder.close())

    assert result == [[1.0], [2.0], [3.0], [4.0]]
    assert [[entry["input_ids"][0] for entry in chunk] for chunk in calls] == [
        [1, 2],
        [3, 4],
    ]


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def post(self, *_args, **_kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def aclose(self):
        return None


def response(status, payload=None):
    return httpx.Response(
        status,
        request=httpx.Request("POST", "http://encoder/encode_batch"),
        json=payload or {},
    )


def test_retries_server_errors_and_preserves_return_order(monkeypatch):
    encoder = ResponseFeatureEncoder(
        EncodingConfig(
            server_url="http://encoder",
            retries=2,
            retry_backoff_s=0,
            retry_max_backoff_s=0,
        )
    )
    original_client = encoder._client
    asyncio.run(original_client.aclose())
    client = FakeClient(
        [
            response(503),
            response(200, {"mean_hidden_states": [[1.0], [2.0]]}),
        ]
    )
    encoder._client = client

    result = asyncio.run(
        encoder._encode_chunk(
            [
                {"input_ids": [1], "prompt_length": 0},
                {"input_ids": [2], "prompt_length": 0},
            ]
        )
    )
    assert result == [[1.0], [2.0]]
    assert client.calls == 2


def test_does_not_retry_nonserver_http_error():
    encoder = ResponseFeatureEncoder(EncodingConfig(server_url="http://encoder", retries=3))
    asyncio.run(encoder._client.aclose())
    client = FakeClient([response(400)])
    encoder._client = client
    with pytest.raises(ValueError, match="HTTP 400"):
        asyncio.run(encoder._encode_chunk([{"input_ids": [1], "prompt_length": 0}]))
    assert client.calls == 1


def test_rejects_wrong_response_count():
    encoder = ResponseFeatureEncoder(EncodingConfig(server_url="http://encoder", retries=1))
    asyncio.run(encoder._client.aclose())
    encoder._client = FakeClient([response(200, {"mean_hidden_states": [[1.0]]})])
    with pytest.raises(ValueError, match="1 vectors for 2 samples"):
        asyncio.run(
            encoder._encode_chunk(
                [
                    {"input_ids": [1], "prompt_length": 0},
                    {"input_ids": [2], "prompt_length": 0},
                ]
            )
        )
