import torch
import torch.nn as nn 

rnn = nn.RNN(input_size=5 , hidden_size=10 , num_layers=1,batch_first=True)
x= torch.randn(2,3,5)
out, hidden  = rnn(x)
print("RNN output shape:" , out.shape)
print("RNN hidden state shape:" , hidden.shape)
