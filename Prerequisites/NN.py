import torch 
import torch.nn as nn 
import torch.optim as optim 

#dataset 
x = torch.tensor([[1.0],[2.0], [3.0], [4.0]])
y = torch.tensor([[2.0],[4.0], [6.0], [8.0]])

#simple neural network 
model = nn.Sequential(
    nn.Linear(1,5),
    nn.ReLU(),
    nn.Linear(5,1)
)

#loss function and optimaizer 
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

#training loop 
for epoch in range(100):
    y_pred = model(x)
    loss = criterion(y_pred , y)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print("predictions:", model(x).detach())
