"""Async client for detached response-mean features from the frozen encoder."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class EncodingConfig:
    server_url: str
    timeout_s: float = 300.0
    retries: int = 4
    retry_backoff_s: float = 0.25
    retry_max_backoff_s: float = 2.0
    max_inflight_requests: int = 2
    max_connections: int = 64
    max_keepalive_connections: int = 16
    max_samples_per_request: int = 32
    max_tokens_per_request: int = 32768

    def __post_init__(self) -> None:
        if not self.server_url.strip():
            raise ValueError("The response encoding server URL is required.")
        if self.timeout_s <= 0:
            raise ValueError("Encoding timeout must be strictly positive.")
        for name in (
            "retries",
            "max_inflight_requests",
            "max_connections",
            "max_keepalive_connections",
            "max_samples_per_request",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"Encoding {name} must be a positive integer.")
        if self.max_tokens_per_request < 0:
            raise ValueError("Encoding max_tokens_per_request must be nonnegative.")


class ResponseFeatureEncoder:
    """Order-preserving chunked HTTP encoder with bounded retries."""

    def __init__(self, config: EncodingConfig):
        self.config = config
        self._client = httpx.AsyncClient(
            timeout=config.timeout_s,
            limits=httpx.Limits(
                max_connections=config.max_connections,
                max_keepalive_connections=config.max_keepalive_connections,
            ),
        )
        self._semaphore = asyncio.Semaphore(config.max_inflight_requests)

    @staticmethod
    def _sequences(samples: list[Any]) -> list[dict[str, Any]]:
        sequences = []
        for index, sample in enumerate(samples):
            tokens = getattr(sample, "tokens", None)
            response_length = getattr(sample, "response_length", None)
            if not isinstance(tokens, list) or not tokens:
                raise ValueError(f"Sample {index} is missing a nonempty tokens list.")
            if (
                isinstance(response_length, bool)
                or not isinstance(response_length, int)
                or response_length < 0
            ):
                raise ValueError(
                    f"Sample {index} has invalid response_length {response_length!r}."
                )
            prompt_length = len(tokens) - response_length
            if prompt_length < 0:
                raise ValueError(
                    f"Sample {index} response_length={response_length} exceeds "
                    f"len(tokens)={len(tokens)}."
                )
            sequences.append(
                {"input_ids": list(tokens), "prompt_length": prompt_length}
            )
        return sequences

    def _chunks(self, sequences: list[dict[str, Any]]):
        chunk: list[dict[str, Any]] = []
        token_count = 0
        for sequence in sequences:
            sequence_tokens = len(sequence["input_ids"])
            sample_limit = len(chunk) >= self.config.max_samples_per_request
            token_limit = (
                bool(chunk)
                and self.config.max_tokens_per_request > 0
                and token_count + sequence_tokens > self.config.max_tokens_per_request
            )
            if sample_limit or token_limit:
                yield chunk
                chunk = []
                token_count = 0
            chunk.append(sequence)
            token_count += sequence_tokens
        if chunk:
            yield chunk

    async def _encode_chunk(
        self, sequences: list[dict[str, Any]]
    ) -> list[list[float]]:
        for attempt in range(1, self.config.retries + 1):
            try:
                async with self._semaphore:
                    response = await self._client.post(
                        f"{self.config.server_url.rstrip('/')}/encode_batch",
                        json={"sequences": sequences},
                    )
                response.raise_for_status()
                payload = response.json()
                hidden_states = payload["mean_hidden_states"]
                if len(hidden_states) != len(sequences):
                    raise ValueError(
                        f"Encoding server returned {len(hidden_states)} vectors "
                        f"for {len(sequences)} samples."
                    )
                return hidden_states
            except httpx.HTTPStatusError as exc:
                retryable = 500 <= exc.response.status_code < 600
                if not retryable or attempt == self.config.retries:
                    raise ValueError(
                        "Response encoding server returned HTTP "
                        f"{exc.response.status_code}."
                    ) from exc
            except httpx.RequestError as exc:
                if attempt == self.config.retries:
                    raise ValueError(
                        "Cannot connect to response encoding server at "
                        f"{self.config.server_url}."
                    ) from exc

            delay = min(
                self.config.retry_max_backoff_s,
                self.config.retry_backoff_s * (2 ** (attempt - 1)),
            )
            await asyncio.sleep(delay)

        raise AssertionError("unreachable encoding retry state")

    async def encode_samples(self, samples: list[Any]) -> list[list[float]]:
        sequences = self._sequences(samples)
        hidden_states: list[list[float]] = []
        for chunk in self._chunks(sequences):
            hidden_states.extend(await self._encode_chunk(chunk))
        if len(hidden_states) != len(samples):
            raise ValueError(
                f"Encoding produced {len(hidden_states)} vectors for {len(samples)} samples."
            )
        return hidden_states

    async def close(self) -> None:
        await self._client.aclose()
