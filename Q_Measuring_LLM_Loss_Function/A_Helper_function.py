import torch

def textToTokenIds(text, tokenizer):
    encoded = tokenizer.encode(text=text, allowed_special={'<|endoftext|>'})
    enoded_tensor = torch.tensor(encoded).unsqueeze(0) # unsqueeze = adds dimension at the 0th position
    return enoded_tensor

def tokenIdstoText(token_ids, tokenizer):
    flatten = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flatten.tolist()) #tolist: convers tensor into python list of ids


