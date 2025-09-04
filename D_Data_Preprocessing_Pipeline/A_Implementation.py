import torch,tiktoken
from B_Input_target_pair.B_Implementation import createDataLoaderV1, GPTDataset_V1
from A_Tokenization.Tokenizer_V2 import SimpleTokenizer_V2


with open(r"C:\Users\vijay\Data Science and Machine Learning\DATA\the-verdict.txt",encoding='utf-8') as f:
    raw_text = f.read()


max_length = 4
dataloader = createDataLoaderV1(txt=raw_text, stride=4, max_length=max_length, shuffle=False, batch_size=8)
data_iter = iter(dataloader)
inputs, target = next(data_iter)

vocab_size = 50267
embed_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size,embed_dim)


token_embeddings = token_embedding_layer(inputs)
# so we are passing the inputs, asking it to fetch the corrsponding vector using the embedding ID from the inputs
# Now every single token id is a 256d vector associated with it, so the size now is [8, 4, 256]
print(token_embeddings.shape)

# add Positional encoding/embedding

context_length = max_length
output_dim = 256
pos_emedding_layer = torch.nn.Embedding(context_length,output_dim)
pos_emdbedding = pos_emedding_layer(torch.arange(max_length))
input_embeddings = token_embeddings+pos_emdbedding
