"""The policy: a small pre-norm, decoder-only transformer. Sampling and task rules live elsewhere."""
import torch
from torch import nn
from torch.nn import functional as F


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, feedforward):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.attention_out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, feedforward), nn.GELU(),
                                nn.Linear(feedforward, width))

    def forward(self, hidden, allowed):
        batch, length, width = hidden.shape
        q, k, v = self.qkv(self.norm1(hidden)).reshape(
            batch, length, 3, self.heads, width // self.heads
        ).permute(2, 0, 3, 1, 4).unbind(0)
        value = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.)
        hidden = hidden + self.attention_out(value.transpose(1, 2).reshape(batch, length, width))
        return hidden + self.ff(self.norm2(hidden))


class DecoderTransformer(nn.Module):
    """Causal decoder with separate input and output vocabularies.

    Inputs are the three actions plus prompt and PAD tokens; outputs are the
    three actions. The architecture does not depend on grid size.
    """

    def __init__(self, width=128, layers=2, heads=4, feedforward=256, max_length=32,
                 input_vocab_size=5, output_vocab_size=3, pad_token_id=4):
        super().__init__()
        dimensions = (width, layers, heads, feedforward, max_length,
                      input_vocab_size, output_vocab_size)
        if any(type(value) is not int or value < 1 for value in dimensions):
            raise ValueError("Model dimensions and vocabulary sizes must be positive integers")
        if width % heads:
            raise ValueError("Width must be divisible by attention heads")
        if type(pad_token_id) is not int or not 0 <= pad_token_id < input_vocab_size:
            raise ValueError("Padding token must belong to the input vocabulary")
        self.config = dict(width=width, layers=layers, heads=heads,
                           feedforward=feedforward, max_length=max_length,
                           input_vocab_size=input_vocab_size,
                           output_vocab_size=output_vocab_size, pad_token_id=pad_token_id)
        self.pad_token_id = pad_token_id
        self.token_embedding = nn.Embedding(input_vocab_size, width, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_length, width)
        self.blocks = nn.ModuleList(DecoderBlock(width, heads, feedforward) for _ in range(layers))
        self.final_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, output_vocab_size)
        self.apply(self._initialize)
        with torch.no_grad():
            self.token_embedding.weight[pad_token_id].zero_()

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def hidden(self, tokens):
        """Final-layer hidden states, one per input token."""
        if tokens.ndim != 2 or not 0 < tokens.shape[1] <= self.config['max_length']:
            raise ValueError("Tokens must fit the nonempty context window")
        if tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("Input token IDs must be integers")
        if ((tokens < 0) | (tokens >= self.config['input_vocab_size'])).any():
            raise ValueError("Input token ID outside the configured vocabulary")
        positions = torch.arange(tokens.shape[1])
        causal = positions[None, :] <= positions[:, None]
        allowed = causal[None, None] & tokens.ne(self.pad_token_id)[:, None, None, :]   # attend to earlier, non-PAD tokens
        hidden = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            hidden = block(hidden, allowed)
        return self.final_norm(hidden)

    def forward(self, tokens):
        """Logits over the three actions after every input token."""
        return self.head(self.hidden(tokens))
