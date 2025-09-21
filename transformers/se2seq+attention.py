import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attn = nn.Linear(hidden_size * 2, hidden_size)
        self.v = nn.Parameter(torch.rand(hidden_size))

    def forward(self, hidden, encoder_outputs):
        # hidden: decoder hidden state (1, hidden_size)
        # encoder_outputs: (seq_len, hidden_size)
        seq_len = encoder_outputs.size(0)
        hidden = hidden.repeat(seq_len, 1)

        # Score function (Bahdanau style)
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), 1)))
        energy = energy @ self.v
        weights = F.softmax(energy, dim=0)

        # Weighted sum
        context = torch.sum(weights.unsqueeze(1) * encoder_outputs, dim=0)
        return context, weights
