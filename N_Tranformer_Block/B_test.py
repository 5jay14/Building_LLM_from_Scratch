from N_Tranformer_Block.A_Implementation import TransformerBlock, GPT2_Configuration
import torch, torch.nn

torch.manual_seed(123)
x = torch.rand(2,4,768)
block = TransformerBlock(GPT2_Configuration)
output = block(x)
print('Input shape: ',x.shape )
print('Output shape: ',output.shape )

# We can see that the dimensions are preserved which is crucial for the trasnformer architecture
# The output is contextually rich vector which encapsulates the information from the entire input sequence
