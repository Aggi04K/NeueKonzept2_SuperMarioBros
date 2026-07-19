import torch
import torch.nn as nn

class MarioCNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MarioCNN, self).__init__()
        # 1. Convolutional Layers
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=input_dim, out_channels=32, kernel_size=8, stride=4), # kernel_size: ranzoomen, 8x8 Pixel, stride: so viele werden übersprungen bis nächstes kernel
            nn.ReLU(),
            
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.ReLU(),
            
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.ReLU()
        )

        # 2. Fully Connected Layers
        self.fc_layers = nn.Sequential(
            nn.Linear(in_features=3136, out_features=512),
            nn.ReLU(),

            nn.Linear(in_features=512, out_features=output_dim) # -> 512 Neuronen entscheiden über Taste, die gedrückt wird
        )

    def forward(self, x):
        x = self.conv_layers(x)
        
        x = x.view(x.size(0), -1) 

        actions = self.fc_layers(x) # Neuronales Netz kann nur mit platten Zahlen umgehen, nicht Matrizen, die in 1 entstanden sidn
   
        return actions