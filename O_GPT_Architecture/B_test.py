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
batch = []
txt1 = "Every effort moves you"
txt2 = "Every day holds a"
batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)
print(batch)

torch.manual_seed(123)
model = GPT2Model(GPT2_Configuration)
out = model(batch)

print('Input shape:', batch)
print('Output Shape:',out.shape)
print(out)

total_parameter = sum(p.numel() for p in model.parameters())
print(total_parameter)

paramters_without_repetition = total_parameter-  (sum(p.numel() for p in model.out_head.parameters()))
print(paramters_without_repetition)
# numel method short for number of elements is used to calculate the total number of parameters in th model paramete

'''
The output tensor has two rows corresponding to the two text samples. Each text sample consists of 4 tokens; 
each token is a 50,257-dimensional vector, which matches the size of the tokenizer's vocabulary.

The embedding has 50,257 dimensions because each of these dimensions refers to a unique token in the vocabulary. 
At the end of this chapter, when we implement the postprocessing code, we will convert these 50,257-dimensional 
vectors back into token IDs, which we can then decode into words.
'''