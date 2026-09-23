import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
from utils import RSNADataset
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
from icnn import ICNNOTBaseline
import pandas as pd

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

def load_ot_models(forward_path, model=None):
    G = ICNNOTBaseline(
            input_dim=256*256,
            hidden_dim=64,
            num_layers=4,
        )

    G.f_model.load_state_dict(torch.load(forward_path))
    G.f_model = G.f_model.cuda()

    # Freeze all models and turn to eval mode
    if model is not None:
        model.eval()
    G.f_model.eval()

    if model is not None:
        for param in model.parameters():
            param.requires_grad = False
    for param in G.f_model.parameters():
        param.requires_grad = False

    return G

def get_predictions(model, G, positive_loader, chexnet_transform):

    data = []

    with torch.no_grad():
        for x_pos in tqdm(positive_loader, total=len(positive_loader)):
            # Transport x_pos to x_neg_hat and x_neg to x_pos_hat
            x_neg_hat = G.map_forward(x_pos.cuda())

            # Transform all three types of images to 3 channels and apply CheXNet transformations
            x_neg_hat_tfm = chexnet_transform(x_neg_hat.cpu().repeat(1, 3, 1, 1)).cuda()

            x_pos_tfm = chexnet_transform(x_pos.cpu().repeat(1, 3, 1, 1)).cuda()

            # Get predictions for all three types of images
            x_neg_hat_pred = model(x_neg_hat_tfm)

            x_pos_pred = model(x_pos_tfm)
            
            data.append({
                "x_pos_pred": x_pos_pred.cpu()[:, 6],
                "x_neg_hat_pred": x_neg_hat_pred.cpu()[:, 6],
            })
    
    # Merge all batches into one tensor for each key
    x_pos_pred_all = torch.cat([batch["x_pos_pred"] for batch in data], dim=0)
    x_neg_hat_pred_all = torch.cat([batch["x_neg_hat_pred"] for batch in data], dim=0)
    
    # Make a label tensor where the first half (positive samples) are 1 and the second half (negative samples) are 0
    labels = torch.ones_like(x_pos_pred_all)

    df = pd.DataFrame({
        "original_prediction": x_pos_pred_all.numpy(),
        "ot_prediction": x_neg_hat_pred_all.numpy(),
        "label": labels.numpy(),
    })

    return df

class Predictor:
    def __init__(self):
        self.model = DenseNet121(14).cuda()
        self.model = torch.nn.DataParallel(self.model).cuda()

        CKPT_PATH = "/data1/sbro/diffusion/universal/ot_flow/rsna/chexnetmodel.pth.tar"
        checkpoint = torch.load(CKPT_PATH)

        state_dict = checkpoint['state_dict']
        # Update key names in state dict
        # Has format: module.densenet121.features.denseblock1.denselayer1.norm.1.weight
        # Want format: module.densenet121.features.denseblock1.denselayer1.norm1.weight
        # Will have norm/conv.1/2/3, so need to replace .norm.1/2/3 with .norm1/2/3 and .conv.1/2/3 with .conv1/2/3
        new_state_dict = {}
        for key in state_dict.keys():
            new_key = key.replace('.norm.1', '.norm1').replace('.norm.2', '.norm2').replace('.norm.3', '.norm3')
            new_key = new_key.replace('.conv.1', '.conv1').replace('.conv.2', '.conv2').replace('.conv.3', '.conv3')
            new_state_dict[new_key] = state_dict[key]
        self.model.load_state_dict(new_state_dict)

        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                            [0.229, 0.224, 0.225])

        self.chexnet_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            normalize,
        ])

        ot_transform = transforms.Compose([
            transforms.Resize(256, antialias=True),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

        n=10000
        lo_dataset = RSNADataset("LO", transform=ot_transform, subset=n)
        n_dataset = RSNADataset("N", transform=ot_transform, subset=n)

        batch_size = 32

        self.positive_loader = DataLoader(
            lo_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )

        self.negative_loader = DataLoader(
            n_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )

    def predict(self, paths, reverse=False):

        G_f = load_ot_models(paths["forward_path"], self.model)
        df = get_predictions(self.model, G_f, self.negative_loader if reverse else self.positive_loader, self.chexnet_transform)
        return df
    
if __name__ == "__main__":
    predictor = Predictor()
    base_path = "saved_models"
    os.makedirs("predictions", exist_ok=True)
    pred_dirs = [x for x in os.listdir(base_path) if "ICNN_f" in x]
    for d in pred_dirs:
        f_path = os.path.join(base_path, d)
        model_name = d.split("final_")[1].split(".pth")[0]
        print(f"Evaluating model: {model_name}")
        df = predictor.predict({"forward_path": f_path})
        df.to_csv(f"predictions/icnn_{model_name}_predictions.csv", index=False)


    pred_dirs = [x for x in os.listdir(base_path) if "ICNN_reverse_f" in x]
    for d in pred_dirs:
        f_path = os.path.join(base_path, d)
        model_name = d.split("final_")[1].split(".pth")[0]
        print(f"Evaluating model: {model_name}")
        df = predictor.predict({"forward_path": f_path}, reverse=True)
        df.to_csv(f"predictions/icnn_reverse_{model_name}_predictions.csv", index=False)