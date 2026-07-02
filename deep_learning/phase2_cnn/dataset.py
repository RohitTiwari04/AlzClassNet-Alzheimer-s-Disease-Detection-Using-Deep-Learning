import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class BrainDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.images = []
        self.labels = []

        for label, folder in enumerate(["normal", "alzheimer"]):
            folder_path = os.path.join(root_dir, folder)
            for img_name in os.listdir(folder_path):
                self.images.append(os.path.join(folder_path, img_name))
                self.labels.append(label)

        # ✅ Transform must be inside __init__
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        
        img = Image.open(self.images[idx]).convert("RGB")
        img = self.transform(img)
        label = self.labels[idx]
        return img, label

        # ✅ Transform must be inside __getitem__
