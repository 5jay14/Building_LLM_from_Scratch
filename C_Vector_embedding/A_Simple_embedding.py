# For the sake of simplicity and illustration purposes, suppose we have a small vocabulary of only 6 words
# (instead of the 50,257 words in the BPE tokenizer vocabulary), and we want to create embeddings of size 3
# (in GPT-3, the embedding size is 12,288 dimensions):
import torch

#  Suppose we have the following four input tokens with IDs 2, 3, 5, and 1:
#  use tensors as everything will be in tensor for mmodel training using backpropogation

input_tokens_ids = torch.tensor([2,1,5,4])

vocab_size = 6
emb_dim = 3
torch.manual_seed(123)

embedding_layer = torch.nn.Embedding(vocab_size,emb_dim)
# this will instantiate embedding layer in PyTorch, setting the random seed to 123 for reproducibility purposes

print(embedding_layer.weight) # these are random wights


# After we instantiated the embedding layer, let's now apply it to a token ID to obtain the embedding vector:
print(embedding_layer(torch.tensor([2])))