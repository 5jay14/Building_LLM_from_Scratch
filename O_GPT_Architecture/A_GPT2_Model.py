import torch.nn as nn
import torch
from N_Tranformer_Block.A_Implementation import TransformerBlock
from K_Layer_Normalisation.B_Layer_Normalization_Class import LayerNorm

device = torch.device("cpu")

GPT2_Configuration = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 1024,  # Context length
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": False  # Query-Key-Value bias
}


class GPT2Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.token_embedding = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.pos_embedding = nn.Embedding(cfg['context_length'],cfg['emb_dim'])
        self.dropout_embedding = nn.Dropout(cfg['drop_rate'])
        self.trf_blocks = nn.Sequential( * [TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        # *(splat operator):unpacks the list so each TransformerBlock is passed as a separate argument to nn.Sequential
        # Ex: nn.Sequential(block1, block2, block3, ...)
        self.final_norm = LayerNorm(cfg['emb_dim'])
        self.out_head = nn.Linear(cfg['emb_dim'], cfg['vocab_size'],bias = False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.token_embedding(in_idx)
        pos_embeds = self.pos_embedding(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.dropout_embedding(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


'''
The init constructor of this GPTModel class initializes the token and positional embedding layers using the 
configurations passed in via a Python dictionary, cfg.

These embedding layers are responsible for converting input token indices into dense vectors and adding positional
information. Next, the init method creates a sequential stack of TransformerBlock modules equal to the number of
layers specified in cfg.

Following the transformer blocks, a LayerNorm layer is applied, standardizing the outputs from the transformer blocks 
to stabilize the learning process.

Finally, a linear output head without bias is defined, which projects the transformer's output into the vocabulary
space of the tokenizer to generate logits for each token in the vocabulary.  The forward method takes a batch of input 
token indices, computes their embeddings, applies the positional embeddings, passes the sequence through the transformer
blocks, normalizes the final output, and then computes the logits, representing the next token's unnormalized
probabilities. We will convert these logits into tokens and text outputs in the next section.
'''