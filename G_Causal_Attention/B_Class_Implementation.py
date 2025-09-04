import torch.nn as nn
import numpy as np
import torch

# This class will be able to handle multiple batches

input_vectors = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]])  # Corresponding input vectors

batch = torch.stack((input_vectors, input_vectors), dim=0)
print(batch.shape)


# This results in a 3D tensor consisting of 2 input texts with 6 tokens each, where each token is a 3-dimensional
# embedding vector.

class CausalAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length,
                 dropout, qkv_bias= False):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)  # New
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))  # New

    # The use of register_buffer in PyTorch is not strictly necessary for all use cases but offers several advantages here.
    # For instance, when we use the CausalAttention class in our LLM, buffers are automatically moved to the appropriate device
    # (CPU or GPU) along with our model, which will be relevant when training the LLM in future chapters.
    # This means we don't need to manually ensure these tensors are on the same device as your model parameters,
    # avoiding device mismatch errors. In Simple, this instance of matri is not going to be trained so it should be in CPU not in GPU

    def forward(self, x):
        b, num_tokens, d_in = x.shape # new batch dimension b
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)  # Changed transpose, because we only want ==> num_tokens & d_in
        attn_scores.masked_fill_(  # New, _ ops are in-place
            self.mask.bool()[:num_tokens, :num_tokens],
            -torch.inf)  # `:num_tokens` to account for cases where the number of tokens in the batch is smaller than the supported context_size
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights)  # New

        context_vec = attn_weights @ values
        return context_vec
