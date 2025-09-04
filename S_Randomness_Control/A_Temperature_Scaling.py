import torch

# To illustrate the probabilistic sampling, using a small vocab to showcase the text generation process with temp
vocab = {
    "closer": 0,
    "every": 1,
    "effort": 2,
    "forward": 3,
    "inches": 4,
    "moves": 5,
    "pizza": 6,
    "toward": 7,
    "you": 8,
}
torch.set_printoptions(sci_mode=False)
inverse_vocab = {v: k for k, v in vocab.items()}

# Assumption,LLM is given the start context "every effort moves you" and generates the following next-token logits:
next_token_logits = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])
#highest is in the 3rd index position which corresponds to forward in the dictionary

next_token_logits2 = next_token_logits/0.1
next_token_logits3 = next_token_logits/5

probas = torch.softmax(next_token_logits2,dim=0)
print(probas)
probas = torch.softmax(next_token_logits3,dim=0)
print(probas)


# To implement a probabilistic sampling process, replace the argmax with the multinomial function in PyTorch:

probas = torch.softmax(next_token_logits,dim=0)
torch.manual_seed(123)
next_token_id = torch.multinomial(probas, num_samples=1).item()
print(next_token_id)
print(inverse_vocab[next_token_id])

def print_sampled_tokens(probas):
    torch.manual_seed(123) # Manual seed for reproducibility
    sample = [torch.multinomial(probas, num_samples=1).item() for i in range(1000)]
    sampled_ids = torch.bincount(torch.tensor(sample))
    for i, freq in enumerate(sampled_ids):
        print(f"{freq} x {inverse_vocab[i]}")

print_sampled_tokens(probas)