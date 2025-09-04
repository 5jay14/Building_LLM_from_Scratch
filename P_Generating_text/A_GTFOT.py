# Generate texts from output tokens
# Input will be in the form of idx = (batch, num_tokens). idx is array of indices in the current context
# tensor[[3698,4568,852,9632]
#        [7896,8521,7456,3211]]

import torch
from O_GPT_Architecture.A_GPT2_Model import GPT2Model
import tiktoken

GPT2_Configuration = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 1024,  # Context length
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": False  # Query-Key-Value bias
}

tokenizer = tiktoken.get_encoding("gpt2")
torch.manual_seed(123)
model = GPT2Model(GPT2_Configuration)


# Main code for this module
def generate_text_simple(modele, idx, max_tokens, context_size):
    for _ in range(max_tokens):
        idx_cond = idx[:, -context_size:]
        # IDX is (batch, n_tokens) array of indices in the current context
        # condition to factor if the input expceeds context size
        # crop current context size if it exceeds the support contex size
        # Eg, if llm supports only 5 tokes(context siez), and the input context size is 10
        # then only the last 5 tokens are used as context

        # Get the prediction, this code is a context manager in PyTorch that tells it:
        # “While inside this block, don’t track gradients for any tensors.”
        with torch.no_grad():
            logits = model(idx_cond)  #dim = [batch, n_tokens, vocabulary]

        #focus only on the last vector. [batch, n_tokens, vocabulary] becomes[batch,vocab_size]
        logits = logits[:, -1, :]

        #Apply softmax
        probs = torch.softmax(logits, dim=-1)

        # Get the index value of the element in vocab with highest prob valie
        idx_next = torch.argmax(probs, dim=-1, keepdim=True)  #batch1

        # Append the sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1).to(idx.device)  # batch, n+1 tokens)
    return idx


