"""Serve response-token means from one frozen model for βBPO."""

import argparse

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModel

from .features import pool_response


class Sequence(BaseModel):
    input_ids: list[int]
    prompt_length: int


class Batch(BaseModel):
    sequences: list[Sequence]


def micro_batches(sequences, token_budget):
    batch, tokens = [], 0
    for sequence in sequences:
        size = len(sequence.input_ids)
        if not size or not 0 <= sequence.prompt_length <= size:
            raise HTTPException(400, "Expected tokens and a valid prompt length")
        if batch and tokens + size > token_budget:
            yield batch
            batch, tokens = [], 0
        batch.append(sequence)
        tokens += size
    if batch:
        yield batch


@torch.no_grad()
def pool(model, batch):
    """Mean of the last hidden states over generated tokens, excluding prompt and padding."""
    width = max(len(seq.input_ids) for seq in batch)
    ids = torch.zeros((len(batch), width), dtype=torch.long, device=model.device)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(batch):
        size = len(seq.input_ids)
        ids[i, :size] = torch.tensor(seq.input_ids, device=ids.device)
        mask[i, :size] = 1

    with torch.autocast("cuda", dtype=model.dtype, enabled=ids.is_cuda and model.dtype != torch.float32):
        hidden = model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    pooled = []
    for i, seq in enumerate(batch):
        response = slice(seq.prompt_length, len(seq.input_ids))
        vector = pool_response(hidden[i, response], mask[i, response])
        pooled.append(vector.cpu().float().tolist())
    return pooled


def serve(model, token_budget):
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.post("/encode_batch")
    async def encode(batch: Batch):
        # Serialize forwards so concurrent training groups share the GPU budget.
        if not batch.sequences:
            raise HTTPException(400, "Expected a nonempty batch")
        vectors = []
        try:
            for group in micro_batches(batch.sequences, token_budget):
                vectors.extend(pool(model, group))
                if model.device.type == "cuda":
                    torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as exc:
            raise HTTPException(503, "Reduce --encoder-batch-tokens") from exc
        return {"mean_hidden_states": vectors}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address for the frozen encoder")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--device", default="cuda:0", help="Device or auto to distribute weights across visible GPUs")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom model code from a trusted checkpoint")
    parser.add_argument("--max-batch-tokens", type=int, default=32768)
    args = parser.parse_args()
    if args.max_batch_tokens <= 0:
        parser.error("--max-batch-tokens must be positive")
    options = {"device_map": "auto"} if args.device == "auto" else {}
    if args.trust_remote_code:
        options["trust_remote_code"] = True
    model = AutoModel.from_pretrained(
        args.model,
        torch_dtype=getattr(torch, args.dtype),
        low_cpu_mem_usage=True,
        attn_implementation=args.attn_implementation,
        **options,
    )
    if args.device != "auto":
        model = model.to(args.device)
    model.eval().requires_grad_(False)
    uvicorn.run(serve(model, args.max_batch_tokens), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
