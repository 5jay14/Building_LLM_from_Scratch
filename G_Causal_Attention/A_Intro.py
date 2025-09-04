# Hiding future words with causal attention
# Set the future words to negative infinity so that they dont influence the current and preceeding words.
# This is applied after we have the attention score and before softmax to ensure no data leakage
# Also include dropout mechanism to ensure better generalisation and participation of all neurons

import torch

import torch
import numpy as np

input_vectors = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]])

d_in = input_vectors.shape[1]
d_out = 2

torch.manual_seed(123)
W_q = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_k = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_v = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

V_q = input_vectors @ W_q
V_k = input_vectors @ W_k
V_v = input_vectors @ W_v


attention_score = V_q @ V_k.T
print(attention_score)

context_length = 6
mask = torch.triu(torch.ones(context_length,context_length),diagonal=1)
print(mask)

causal_mask = attention_score.masked_fill(mask.bool(),-torch.inf)
print(causal_mask)

attention_score_scal = causal_mask /np.sqrt(V_k.shape[1])
print(attention_score_scal)

attn_weights = torch.softmax(attention_score_scal,dim=-1)
print(attn_weights)

dropout = torch.nn.Dropout(p=0.1)  # 10% dropout rate
attn_weights = dropout(attn_weights)
print(attn_weights)

context_vectors = attn_weights @ V_v
print(context_vectors)