import torch

# In top_k sampling, we can restrict the sampled tokesn to the top-k most likely tokens and
# exclude others for text generations

vocab = {"closer": 0, "every": 1, "effort": 2, "forward": 3, "inches": 4, "moves": 5, "pizza": 6, "toward": 7, "you": 8}
torch.set_printoptions(sci_mode=False)
inverse_vocab = {v: k for k, v in vocab.items()}

next_token_logits = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])

top_k = 3

# THe built in pytoch function returns the logits score and its indices
top_logits, top_logits_pos = torch.topk(next_token_logits, top_k)

print(top_logits)
print(top_logits_pos)

# replace the other logits with -inf

new_logits = torch.where(condition= next_token_logits < top_logits[-1], input=torch.tensor(float('-inf')),
                         other=next_token_logits)
print(new_logits)
temperature = 0.1
temperature_logits = new_logits/temperature
print(temperature_logits)

topk_probas = torch.softmax(new_logits,dim=0)
print(topk_probas)

next_token_id = torch.multinomial(topk_probas, num_samples=1).item()
print(inverse_vocab[next_token_id])