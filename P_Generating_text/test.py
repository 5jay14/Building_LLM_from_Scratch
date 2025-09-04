import tiktoken
import torch
from P_Generating_text.A_GTFOT import generate_text_simple
from O_GPT_Architecture.A_GPT2_Model import GPT2Model

tokenizer = tiktoken.get_encoding('gpt2')
start_context = "Hello, I am"
encoded = tokenizer.encode(start_context)
print("encoded:", encoded)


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

encoded_tensor = torch.tensor(encoded).unsqueeze(0)  #dimension 0 = row
print("encoded_tensor.shape:", encoded_tensor.shape)

model.eval()  #A
out = generate_text_simple(modele=model, idx=encoded_tensor,
                           max_tokens=6, context_size=GPT2_Configuration["context_length"])
print("Output:", out)
print("Output length:", len(out[0]))

decoded_text = tokenizer.decode(out.squeeze(0).tolist())
print(decoded_text)