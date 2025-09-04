import torch

# This lecture covers ths attention mechanism without trainable weights

words = ['Your', 'journey', 'starts', 'with', 'one', 'step']
input_vectors = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]])  # Corresponding input vectors

# Lets take the 2nd word 'Journey' as a query vector for this example to calucate attention score. Each element in the vector
# shows the score of how much its related to
query = input_vectors[1]
atten_score_2 = torch.empty(input_vectors.shape[0])

for i, x_i in enumerate(input_vectors):
    atten_score_2[i] = torch.dot(x_i,query)
    #print(f'The attention score of the query Journey with the word:{words[i]} is:', atten_score_2[i])

attn_weights_2 = torch.softmax(atten_score_2,dim=0)
#print(attn_weights_2) # normalize the resultant attention scores using pytorch softmax

# Cotext vector = Multiply the input vectors with resultant attention score of the query and then
# Sum all the resultant vectors in that position


context_vec_2 = torch.zeros(query.shape)
for i,x_i in enumerate(input_vectors):
    context_vec_2+= attn_weights_2[i] * x_i
print(context_vec_2)

# Now, expand the computation to all the query vectors, below code efficietly finds the dot product
attention_scores = input_vectors @ input_vectors.T

# apply softmax
atten_weights = torch.softmax(attention_scores, dim=-1)
print(atten_weights)

"""
Where to apply the normalization?
dim = 0 → first axis (rows in 2D)
dim = 1 → second axis (columns in 2D)
dim = -1 → last axis (always) This is useful when you’re not sure how many dimensions the tensor 
has especially in deep learning where tensors can be 2D, 3D, 4D, etc.
"""

#now find the context_vectors

context_vectors = atten_weights @ input_vectors
print(context_vectors)


