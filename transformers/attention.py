import torch 
import torch.nn.functional as F  # Fixed typo

torch.manual_seed(0)
words = torch.randn(3, 4)        # Fixed typo
print(" word embeddings(AI):")
print(words)

W_Q = torch.randn(4, 4)
W_K = torch.randn(4, 4)
W_V = torch.randn(4, 4)

Q = words @ W_Q
K = words @ W_K
V = words @ W_V

# Step 2: Calculate attention scores
scores = Q @ K.T  # (3x3 matrix: relation of each word with every other word)

# Step 3: Scale and apply softmax
d_k = K.shape[-1]
attention_weights = F.softmax(scores / d_k**0.5, dim=-1)

print("\nAttention weights (how much each word looks at others):")
print(attention_weights)

# Step 4: Multiply weights with Values
output = attention_weights @ V
print("\nFinal output representations:")
print(output)