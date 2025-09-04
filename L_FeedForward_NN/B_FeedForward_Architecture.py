import torch.nn as nn
import torch
from L_FeedForward_NN.A_GELU import GELU

GPT_CONFIG_124M = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 1024,  # Context length
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": False  # Query-Key-Value bias
}

# 2 batches

class feedforward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg['emb_dim'], 4 * cfg['emb_dim']),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]))
# nn.Sequential is pytorch module for chaining NN together. Can define and chain multiple Neural networks together

    def forward(self, x):
        return self.layers(x)