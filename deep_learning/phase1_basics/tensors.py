import torch

# Scalar
a = torch.tensor(5)
print("Scalar:", a)

# Vector
v = torch.tensor([1.0, 2.0, 3.0])
print("Vector:", v)

# Matrix
m = torch.tensor([[1, 2], [3, 4]])
print("Matrix:\n", m)

# Random tensor (like image)
img = torch.rand(1, 3, 224, 224)
print("Image tensor shape:", img.shape)
