from I_Multihead_Causal_with_weights_splits.A_Implementation_Class import MultiAttentionHead
from K_Layer_Normalisation.B_Layer_Normalization_Class import LayerNorm
from L_FeedForward_NN.B_FeedForward_Architecture import feedforward
from M_Shortcut_Connections.A_Implementation import DeepNeuralNetwork
import torch
import torch.nn as nn

# THis given code defines a transformer block class in pytorch that inludes a multi head attention mechanism and a
# FF network, both configured based on the below dictionary

# Layer normalization is applied before eacg of these two componenets and dropout is applied after them to regularize
# the model and prevent overfitting
GPT2_Configuration = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 1024,  # Context length
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": False  # Query-Key-Value bias
}


# look at the GPT-2 diagram to understand the code below

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiAttentionHead(d_in=cfg['emb_dim'],
                                      d_out=cfg['emb_dim'],
                                      context_length=cfg['context_length'],
                                      dropout=0.0,
                                      num_heads=cfg["n_heads"],
                                      qkv_bias=cfg['qkv_bias'])
        self.ff = feedforward(cfg)
        self.norm1 = LayerNorm(cfg['emb_dim'])
        self.norm2 = LayerNorm(cfg['emb_dim'])
        self.drop_shortcut = nn.Dropout(cfg['drop_rate'])

    # following the same architecture showed in GPT 2

    def forward(self, x):
        # shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)  # Shape is [batch_size, num_tokens, emb_zise]
        x = self.drop_shortcut(x)
        x = x + shortcut  # add the original input back

        # shortcut connection for FF block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x