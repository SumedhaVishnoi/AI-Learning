import torch
import torch.nn as nn

# Multi-Head Attention module from PyTorch
mha = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)

# Input: 1 sentence with 3 words, embedding size = 8
x = torch.rand(1, 3, 8)  # (batch, seq_len, embed_dim)

# Self-attention → Q=K=V = x
output, weights = mha(x, x, x)

print("Output Shape:", output.shape)   # (1, 3, 8)
print("Attention Weights Shape:", weights.shape)  # (1, 3, 3)
