import torch
import torch.nn as nn
from A_Implementation import DeepNeuralNetwork

layer_sizes = [3, 3, 3, 3, 3,1]
# each layer accepts 3 input values and eturns 3 output values. The last layer returns a single output value
sample_input = torch.tensor([[1.,0.,-1.]])
model_without_shortcut = DeepNeuralNetwork(layer_sizes, use_shortcut=False)
model_with_shortcut = DeepNeuralNetwork(layer_sizes, use_shortcut=True)

def print_gradients(model, x):
        # Forward pass
        output = model(x)
        target = torch.tensor([[0.]])

        # Calculate loss based on how close the target and output are
        loss = nn.MSELoss()
        loss = loss(output, target)

        # Backward pass to calculate the gradients
        loss.backward()

        for name, param in model.named_parameters():
            if 'weight' in name:
                # Print the mean absolute gradient of the weights
                print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")

'''
In the preceding code, we specify a loss function that computes how close the model output and a user-specified target 
(here, for simplicity, the value 0) are.  Then, when calling loss.backward(), PyTorch computes the loss gradient for 
each layer in the model. 

We can iterate through the weight parameters via model.named_parameters(). Suppose we have a 3×3 weight parameter 
matrix for a given layer. In that case, this layer will have 3×3 gradient values, and we print the mean absolute 
gradient of these 3×3 gradient values to obtain a single gradient value per layer to compare the gradients between 
layers more easily'''


torch.manual_seed(123)
print_gradients(model_without_shortcut,sample_input)
# # As we can see based on the output of the print_gradients function, the gradients become smaller as we progress
# # from the last layer (layers.4) to the first layer (layers.0), which is a phenomenon called the vanishing gradient problem.
print("")
print_gradients(model_with_shortcut,sample_input)

# As we can see, based on the output, the last layer (layers.4) still has a larger gradient than the other layers.
# However, the gradient value stabilizes as we progress towards the first layer (layers.0) and doesn't shrink to a vanishingly small value.