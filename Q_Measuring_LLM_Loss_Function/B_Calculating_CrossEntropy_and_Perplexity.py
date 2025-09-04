import torch.nn
from O_GPT_Architecture.A_GPT2_Model import GPT2Model
from P_Generating_text.A_GTFOT import generate_text_simple
from Q_Measuring_LLM_Loss_Function.A_Helper_function import tokenIdstoText, textToTokenIds
import tiktoken

# Using the model from the previous lecture to generate text
# additionally defining two new functions to convert text to token ids and token ids to tokens
# reduced the context length to speed up computation

GPT2_Configuration = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 256,  # Context length,
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": False  # Query-Key-Value bias
}

torch.manual_seed(123)
model = GPT2Model(GPT2_Configuration)
model.eval()  # disable dropout during inference

start_context = 'Every efforts moves you'
tokenzier = tiktoken.get_encoding('gpt2')
tokenIds = generate_text_simple(modele=model, idx=textToTokenIds(start_context, tokenzier),
                                max_tokens=10, context_size=GPT2_Configuration['context_length'])
print('Output text:\n', tokenIdstoText(token_ids=tokenIds, tokenizer=tokenzier))

#model is generating gibberish as it isnt trained

#CALCULATING THE LOSS: CROSS ENTROPY AND PERPLEXITY
# Suppose we have a tensor containing inputs token ids for 2 training example(2 rows/batches)
# and we also have the target containing tokensIds of the token we want the model to generate.
# notice the target is just shifted by 1 position

inputs = torch.tensor([[16833, 3626, 6100],  #every effort moves
                       [40, 1107, 588]])  # i really like

targets = torch.tensor([[3626, 6100, 345],  # effort moved YOU
                        [1107, 588, 11311]])  # really like chocolate

# Feeding this input to the model will give the logits for the 2 input batch of 3 tokens each
# Each logit vector is 50257 dimension. Apply softmax to turn the logits into probabilities

with torch.no_grad():
    logits = model(inputs)

probas = torch.softmax(logits, dim=-1)
print(probas.shape)

# apply argmax to get the position of the highest score in the vector

token_ids = torch.argmax(probas, dim=-1, keepdim=True)
print(token_ids, token_ids.shape)  #this gives 2/3/1 tensor

# decoded output shows that it is not matching with what we intended


print(f'Target of Batch1:{tokenIdstoText(targets[0], tokenzier)}')
print(f'Batch1 output:{tokenIdstoText(token_ids[0].flatten(), tokenzier)}')
#flattening turns the words vector into a row like a sentence


text_idx = 0
target_probas1 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print(f'Probabilities of Batch 1 targets {target_probas1}')  # all the tokens with prob close to 0
# in batch 1, for each of the 3 positions, grab the probabilities from vocab index
# from the probas tensor with a shape 2,3,50257 text_idx = batch selection 1 or 2
# [0,1,2] is selecting elements in that indices, 3 tokens
# targets[text_idx] [3626, 6100, 345]: grabbing the probability of the indices [0,1,2]


text_idx = 1
target_probas2 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print(f'Probabilities of Batch 2 targets {target_probas2}')  #All the tokens with prob close to 00

# Prep for calculating the cross entropy score
# we want to maximise the probabilities of these elements close to 1
# in maths, it is easier to maximiise the log of the prob than the score itself.

# Compute the log of probabilities
# first merge the target of both batches
log_probas = torch.log(torch.cat((target_probas1, target_probas2)))

# take the mean
avg_log_probas = torch.mean(log_probas)
print(avg_log_probas)

# take the negative
neg_avg_log_probas = avg_log_probas * - 1
print(neg_avg_log_probas)

# the goal is to take this close to the 0 by optimizing models weight
# in dl, instead of maximizing the avg log prob, it is standard convention to minimize the negative log likelihood
# instead of maximing avg_log_probas (-10.6715) to 0, we minimize the neg_avg_log_probas to 0

# pytorch provides implmentation for previous steps

#Check the shape first

print(logits.shape) # batch, n_tokens, vocab_size
print(targets.shape) # n_tokens, vocab_size


# for pytoch.cross entropy, we need to flatten the these tensors and combine them on the batch dimension
logits_flatten = logits.flatten(0,1) # flatten(input tensor, start dim, end dim), by default sd = 0, first
targets_flatten = targets.flatten()

print(logits_flatten.shape)
print(targets_flatten.shape)

# Note: Targets are the tokens ids which also reprsent the index positions in the logits tensor which we want to
# maximise. The cross entropy function in pytorch will automatically take care of applying softmax and taking the log
# prob computation interanlly over those token indices in the logits that are to be maximized


loss = torch.nn.functional.cross_entropy(logits_flatten,targets_flatten)
print(loss)


perplexity_Score = torch.exp(loss)
print(perplexity_Score)