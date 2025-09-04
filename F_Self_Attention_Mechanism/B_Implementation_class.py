import torch.nn as nn
import numpy as np
import torch


class self_Attention(nn.Linear):
    def __init__(self, dim_in, dim_out, qkv_bias=False):
        super().__init__()
        self.W_Query = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.W_Key = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.W_Value = nn.Linear(dim_in, dim_out, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_Key(x)
        queries = self.W_Query(x)
        values = self.W_Value(x)

        att_score = queries @ keys.T
        pre_att_weight = att_score / np.sqrt(att_score[1])
        att_weight = torch.softmax(pre_att_weight, dim=-1)

        context_vect = att_weight @ values
        return context_vect