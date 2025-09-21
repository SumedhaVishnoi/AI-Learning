import torch
import torch.nn as nn
import torch.optim as optim

#data prep
# Example text
text = "hello"

# Create vocabulary
chars = list(set(text))   # unique characters
char2idx = {c: i for i, c in enumerate(chars)}
idx2char = {i: c for i, c in enumerate(chars)}

# Convert text to numbers
seq_in  = [char2idx[c] for c in text[:-1]]  # "hell"
seq_out = [char2idx[c] for c in text[1:]]   # "ello"

# Tensors
X = torch.tensor([seq_in], dtype=torch.long)  # input
Y = torch.tensor([seq_out], dtype=torch.long) # output

#model
class SimpleRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size, output_size):
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.embed = nn.Embedding(vocab_size, hidden_size)   # char → vector
        self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)        # output layer

    def forward(self, x, hidden):
        x = self.embed(x)                     # (batch, seq, hidden)
        out, hidden = self.rnn(x, hidden)     # RNN processing
        out = self.fc(out)                    # Map to vocab size
        return out, hidden

# Initialize
vocab_size = len(chars)
hidden_size = 8
model = SimpleRNN(vocab_size, hidden_size, vocab_size)

#train 
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(200):
    hidden = torch.zeros(1, 1, hidden_size)   # (num_layers, batch, hidden_size)
    
    output, hidden = model(X, hidden)
    loss = criterion(output.view(-1, vocab_size), Y.view(-1))
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 50 == 0:
        pred = output.argmax(dim=2)
        pred_text = ''.join([idx2char[i.item()] for i in pred[0]])
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Prediction: {pred_text}")
