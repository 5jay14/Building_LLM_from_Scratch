import torch
from H_Multihead_Causal.A_Implementation import MultiHeadAttentionWrapper

# Currently the process is run sequentially, this can be improved by running parallely through matrix multiplication
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]])
batch = torch.stack((inputs, inputs), dim=0)
print('INPUT_SHAPE:', inputs.shape)
print('BATCH_SHAPE:', batch.shape)

torch.manual_seed(123)
d_in = inputs.shape[1]
d_out = 2
context_length = inputs.shape[0]
mha = MultiHeadAttentionWrapper(d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs = mha(batch)

print(context_vecs)