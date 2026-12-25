"""Collective non-finite-gradient check for the opt-in skip-update path."""

import math

import torch
import torch.distributed as dist


def check_optimizer_gradients(optimizer):
    """Prepare gradients and return (valid, norm), agreeing across train ranks.

    Always compute the norm: BF16 optimizers without a loss scaler do not
    detect non-finite gradients in prepare_grads(). No parameters are updated.
    """
    found_inf = optimizer.prepare_grads()
    grad_norm = optimizer.get_grad_norm()
    valid = not bool(found_inf) and math.isfinite(float(grad_norm))
    if dist.is_initialized():
        device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else "cpu"
        invalid = torch.tensor(int(not valid), device=device, dtype=torch.int32)
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
        valid = invalid.item() == 0
    return valid, grad_norm
