import torch
import os
from PIL import Image
import torch.nn as nn
import torchvision
from sklearn.neighbors import NearestNeighbors
import numpy as np

class RSNADataset(torch.utils.data.Dataset):
    def __init__(self, class_name, transform=None, subset=None):
        if class_name not in ["LO", "N", "NN"]:
            raise ValueError("class_name must be one of 'LO', 'N', or 'NN'")
        root_dir = os.path.join("pngs", class_name)

        num_files = len(os.listdir(root_dir))
        if subset is not None:
            num_files = min(num_files, subset)

        self.imgs = []

        with torch.no_grad():
            for i, filename in enumerate(os.listdir(root_dir)):
                if i >= num_files:
                    break
                try:
                    img_path = os.path.join(root_dir, filename)
                    img = Image.open(img_path).convert('L')
                    encoded = transform(img)
                    self.imgs.append(encoded)
                except Exception as e:
                    print(f"Error loading image {filename}: {e}")

        self.imgs = torch.stack(self.imgs)  # Stack list of tensors into a single tensor

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = self.imgs[idx]
        return img

class DenseNet121(nn.Module):
    """Model modified.

    The architecture of our model is the same as standard DenseNet121
    except the classifier layer which has an additional sigmoid function.

    """
    def __init__(self, out_size):
        super(DenseNet121, self).__init__()
        self.densenet121 = torchvision.models.densenet121(pretrained=True)
        num_ftrs = self.densenet121.classifier.in_features
        self.densenet121.classifier = nn.Sequential(
            nn.Linear(num_ftrs, out_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.densenet121(x)
        return x
    
def compute_generated_knn_enrichment(transported_data, real_data, k=10):
    transported_data = np.asarray(transported_data)
    real_data = np.asarray(real_data)

    combined = np.vstack([transported_data, real_data])

    # 0 = transported/generated, 1 = real male
    labels = np.array(
        [0] * len(transported_data) +
        [1] * len(real_data)
    )

    nn = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
        algorithm="auto",
    )
    nn.fit(combined)

    _, indices = nn.kneighbors(transported_data)

    # remove self-neighbor
    neighbor_labels = labels[indices[:, 1:]]

    # fraction of neighbors that are also transported/generated
    enrichment_per_sample = (neighbor_labels == 0).mean(axis=1)
    enrichment_mean = enrichment_per_sample.mean()

    baseline = (len(transported_data) - 1) / (
        len(transported_data) + len(real_data) - 1
    )

    return {
        "enrichment": float(enrichment_mean),
        "baseline": float(baseline),
        "excess": float(enrichment_mean - baseline),
    }