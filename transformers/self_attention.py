import torch
import torch.nn.functional as F

# Example: 3 words, embedding size = 4
X = torch.tensor([[1.0, 0.5, 0.2, 0.1],
                  [0.3, 0.8, 0.4, 0.2],
                  [0.9, 0.1, 0.7, 0.3]])  # shape (3, 4)

# Random weight matrices
d_k = 4
W_Q = torch.rand((4, 4))
W_K = torch.rand((4, 4))
W_V = torch.rand((4, 4))

Q = X @ W_Q
K = X @ W_K
V = X @ W_V

# Compute scores
scores = (Q @ K.T) / torch.sqrt(torch.tensor(d_k).float())

# Softmax attention
weights = F.softmax(scores, dim=-1)

# Weighted sum
output = weights @ V

print("Attention Weights:\n", weights)
print("Output Representation:\n", output)
