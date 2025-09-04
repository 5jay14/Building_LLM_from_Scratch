import torch
from O_GPT_Architecture.A_GPT2_Model import GPT2Model
from Q_Measuring_LLM_Loss_Function.A_Helper_function import textToTokenIds, tokenIdstoText
from S_Randomness_Control.C_TopK_TS import generate
import tiktoken

torch.manual_seed(123)

with open(r"C:\Users\vijay\Downloads\the-verdict.txt", encoding="utf-8") as text:
    data = text.read()
#print("Characters in dataset:", len(data))

tokenizer = tiktoken.get_encoding("gpt2")

GPT_CONFIG_124M = {
    "vocab_size": 50257,      # Vocabulary size
    "context_length": 256,    # Context length
    "emb_dim": 768,           # Embedding dimension
    "n_heads": 12,            # Number of attention heads
    "n_layers": 12,           # Number of layers
    "drop_rate": 0.1,         # Dropout rate
    "qkv_bias": False         # Query-Key-Value bias
}

torch.manual_seed(123)
device = torch.device("cpu")
model = GPT2Model(GPT_CONFIG_124M).to(device)

token_ids=generate(model=model,idx=textToTokenIds('Every effort moves you',tokenizer),max_new_tokens=15,
         context_size=GPT_CONFIG_124M['context_length'],temperature=0.9, top_k=25)

print("Output text:\n", tokenIdstoText(token_ids, tokenizer))