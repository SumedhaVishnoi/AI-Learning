import torch as nn 
import torch.nn as nn
import torch.nn.functional as F 

class BahdanauAttention(nn.module):
    def __init__(self, hidden_size):
        super(BahdanauAttention, self).__init__()
        self.hidden_size = hidden_size
        self.W1 = nn.Linear(hidden_size, hidden_size)
        self.W2 = nn.Linear(hidden_size, hidden_size)
        self.V = nn.Linear(hidden_size, 1)

    def forward(self, query, values):
        # query shape: (batch_size, hidden_size)
        # values shape: (batch_size, seq_len, hidden_size)
        
        # Expand query to match the dimensions of values
        query_with_time_axis = query.unsqueeze(1)  # (batch_size, 1, hidden_size)
        
        # Calculate the score
        score = self.V(torch.tanh(self.W1(values) + self.W2(query_with_time_axis)))  # (batch_size, seq_len, 1)
        
        # Calculate the attention weights
        attention_weights = F.softmax(score, dim=1)  # (batch_size, seq_len, 1)
        
        # Compute the context vector as the weighted sum of values
        context_vector = attention_weights * values  # (batch_size, seq_len, hidden_size)
        context_vector = torch.sum(context_vector, dim=1)  # (batch_size, hidden_size)
        
        return context_vector, attention_weights
    