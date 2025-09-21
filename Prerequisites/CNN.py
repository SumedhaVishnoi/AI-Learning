import torch 
import torch.nn as nn 
import torch.nn.functional as F 

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16*13*13, 10) # assuming input image size is 28x28
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = x.view(-1, 16*13*13)
        x = self.fc1(x)
        return x

model = SimpleCNN()
print(model)
