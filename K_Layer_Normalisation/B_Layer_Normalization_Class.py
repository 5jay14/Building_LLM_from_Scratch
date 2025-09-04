import torch.nn as nn
import torch

# This specific implementation of layer Normalization operates on the last dimension of the input tensor x,
# which represents the embedding dimension (emb_dim).

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5 #variable epsilon is a small constant added to the variance to prevent division by zero during normalization.
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
        '''The scale and shift are two trainable parameters (of the same dimension as the input) that the LLM 
        automatically adjusts during training if it is determined that doing so would improve the model's performance 
        on its training task.This allows the model to learn appropriate scaling and shifting that best suit the data
        it is processing'''

    def forward(self, x):
        torch.set_printoptions(sci_mode=False)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        # Bias is set to False because -  in the variance calculation, we divide by the number of inputs n in the
        # variance formula.This approach does not apply Bessel's correction, which typically uses n-1 instead of n in
        # the denominator to adjust for bias in sample variance estimation.For large-scale language models (LLMs),
        # where the embedding dimension n is significantly large, the difference between using n and n-1 is
        # practically negligible
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift



