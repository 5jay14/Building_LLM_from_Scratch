import torch.nn as nn
import torch
from L_FeedForward_NN.A_GELU import GELU

class DeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU())
        ])
        # Chaining different layers together, Maximun allocation of layers here is 5 layers
        # Elements are layer here, layers input(dimensio) will be supplied during the implementation

        # The code implements a deep neural network with 5 layers, each consisting of a Linear layer and a GELU
        # activation function.
        # In the forward pass, we iteratively pass the input through the layers and optionally add the shortcut
        # connections if the self.use_shortcut attribute is set to True.

    def forward(self, x):
        for layer in self.layers:
            # Compute the output of the current layer
            layer_output = layer(x)
            # Check if shortcut can be applied
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output
            else:
                x = layer_output
        return x
    # Output of previous layer is added to the 2nd layer output and so on

