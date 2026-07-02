import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class MRIDataset(Dataset):
    def __init__(self, root_dir):
        self.images = []
        self.labels = []

        classes = [
            "non_demented",
            "very_mild_dementia",
            "mild_dementia",
            "moderate_dementia"
        ]

        for label, cls in enumerate(classes):
            folder = os.path.join(root_dir, cls)
            for img_name in os.listdir(folder):
                self.images.append(os.path.join(folder, img_name))
                self.labels.append(label)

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
        return img, self.labels[idx]
