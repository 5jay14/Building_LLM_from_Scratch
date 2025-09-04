import torch

from G_Causal_Attention.B_Class_Implementation import CausalAttention

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]])

d_in = 3
d_out = 2

batch = torch.stack((inputs, inputs), dim=0)
print(batch.shape)
# 2 inputs with 6 tokens each, and each token has embedding dimension 3. torch.Size([2, 6, 3])

torch.manual_seed(123)
context_length = batch.shape[1]
CA = CausalAttention(d_in, d_out, context_length, 0.0)
context_vecs = CA(batch)

print("context_vecs.shape:", context_vecs.shape)
print("context_vecs", context_vecs)