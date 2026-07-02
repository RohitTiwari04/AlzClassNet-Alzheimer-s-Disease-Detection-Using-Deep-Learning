import torch
from torch.utils.data import DataLoader
from dataset import BrainDataset
from model import CNNBaseline

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = BrainDataset("dataset")
loader = DataLoader(dataset, batch_size=8, shuffle=True)

model = CNNBaseline().to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    total_loss = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "cnn_baseline.pth")
