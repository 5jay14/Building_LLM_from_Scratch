# Lets take in 2 batches and produce normalized outputs for each batch

import torch.nn as nn
import torch

torch.manual_seed(123)
batch_example = torch.randn(2, 5)
print(batch_example, batch_example.shape)
stacked_layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
out = stacked_layer(batch_example)

mean = out.mean(dim=-1,keepdim=True)
var = out.var(dim=-1, keepdim=True)
# -1 coz, we want the mean across columns, keepdim = True,to maintain the dimension
# This is because -1 refers to the tensor's last dimension, which corresponds to the columns in a 2D tensor.
 # When true, dimension is 2X1 matrix, when false its a 2d vector


# Applying the normalisation to the layers output obtained earlier
out_norm = (out - mean) / torch.sqrt(var)
print(out_norm)
mean = out_norm.mean(dim=-1, keepdim=True)
var = out_norm.var(dim=-1, keepdim=True)


torch.set_printoptions(sci_mode=False) # Very very close to zero, we can turn off the scientific notation
print('Normalized values:', out_norm)
print('Mean:', mean)  # 0
print('Variance:', var)  # 1
torch.set_printoptions(sci_mode=False)
