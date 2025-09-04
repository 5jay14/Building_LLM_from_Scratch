import torch
import numpy as np

input_vectors = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]])  # Corresponding input vectors


d_in = input_vectors.shape[1]
d_out = 2

torch.manual_seed(123)
W_q = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_k = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_v = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

V_q = input_vectors @ W_q
V_k = input_vectors @ W_k
V_v = input_vectors @ W_v

# This will give vectors with 2 dimension for each input, 6 rows, each row with 2 dimension
print(V_k.shape)

# Next compute the attention score between Qwery and Key,
attention_score = V_q @ V_k.T # .T is for transpose, it is done to enable vector multiplication
print(attention_score) #  dimensions are now 6*6 attention matric, each row give the attention score between the key and query


# Important, before normalising, we need to scale it with square root of keys dimension ==> 2. Hence the name

print(V_k.shape)
attention_weights_pre_norm = attention_score / np.sqrt(V_k.shape[1])

# Normalise using softmax
attention_weights = torch.softmax(attention_weights_pre_norm, dim=-1)
print(attention_weights, attention_weights[1].sum())

# Compute Context vector by multiplying value vector with scaled attention weights

context_vectors = attention_weights @ V_v
print(context_vectors)

