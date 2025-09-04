import torch.nn as nn
import torch
from L_FeedForward_NN.B_FeedForward_Architecture import feedforward

GPT_CONFIG_124M = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 1024,  # Context length
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": False  # Query-Key-Value bias
}



ffn = feedforward(GPT_CONFIG_124M)
x = torch.rand(2, 3, 768) # 2 batches, 3 tokens with 768 dimension
out = ffn(x)
print(out.shape)