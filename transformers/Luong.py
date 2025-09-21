class LuongAttention(nn.Module):
    def __init__(self, hidden_size, method="dot"):
        super(LuongAttention, self).__init__()
        self.method = method
        if method == "general":
            self.W = nn.Linear(hidden_size, hidden_size)
        elif method == "concat":
            self.W = nn.Linear(hidden_size * 2, hidden_size)
            self.v = nn.Parameter(torch.rand(hidden_size))

    def score(self, hidden, encoder_output):
        if self.method == "dot":
            return torch.sum(hidden * encoder_output, dim=2)
        elif self.method == "general":
            return torch.sum(hidden * self.W(encoder_output), dim=2)
        elif self.method == "concat":
            energy = torch.tanh(self.W(torch.cat((hidden, encoder_output), dim=2)))
            return torch.sum(self.v * energy, dim=2)

    def forward(self, hidden, encoder_outputs):
        # hidden: (batch, 1, hidden_size)
        # encoder_outputs: (batch, seq_len, hidden_size)
        hidden = hidden.unsqueeze(1)
        scores = self.score(hidden, encoder_outputs)
        attn_weights = F.softmax(scores, dim=1).unsqueeze(1)
        context = torch.bmm(attn_weights, encoder_outputs)
        return context, attn_weights
