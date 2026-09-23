import torch
import torchvision.transforms as transforms
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
from utils import (
    RSNADataset, 
    DenseNet121,
    compute_generated_knn_enrichment
)
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import argparse

from icnn import ICNNOTBaseline
from straight_ot import CNNMap

def load_ot_models(t_path, model=None, model_type="straight"):
    if model_type == "straight" or model_type == "neural":
        T = CNNMap(in_ch=1, base=64)

        T.load_state_dict(torch.load(t_path))
        T = T.cuda()

        # Freeze all models and turn to eval mode
        if model is not None:
            model.eval()
        T.eval()
    elif model_type == "icnn":
        T = ICNNOTBaseline(
            input_dim=256*256,
            hidden_dim=64,
            num_layers=4,
        )

        T.f_model.load_state_dict(torch.load(t_path))
        T.f_model = T.f_model.cuda()

        # Freeze all models and turn to eval mode
        if model is not None:
            model.eval()
        T.f_model.eval()
    else:
        raise ValueError("model_type must be one of 'straight', 'neural', or 'icnn'")

    if model is not None:
        for param in model.parameters():
            param.requires_grad = False
    for param in T.parameters():
        param.requires_grad = False

    return T

def apply_map(T, x):
    if isinstance(T, CNNMap):
        return T(x)
    elif isinstance(T, ICNNOTBaseline):
        return T.map_forward(x)
    else:
        raise ValueError("T must be an instance of CNNMap or ICNNOTBaseline")

def get_predictions(model, G_f, positive_loader, chexnet_transform):

    data = []
    original_images = []
    transported_images = []

    with torch.no_grad():
        for x_pos in tqdm(positive_loader, total=len(positive_loader)):
            # Transport x_pos to x_neg_hat
            x_neg_hat = apply_map(G_f, x_pos.cuda())

            # Transform images to 3 channels and apply CheXNet transformations
            x_neg_hat_tfm = chexnet_transform(x_neg_hat.cpu().repeat(1, 3, 1, 1)).cuda()
            x_pos_tfm = chexnet_transform(x_pos.cpu().repeat(1, 3, 1, 1)).cuda()

            # Get predictions
            x_neg_hat_pred = model(x_neg_hat_tfm)
            x_pos_pred = model(x_pos_tfm)
            
            data.append({
                "x_pos_pred": x_pos_pred.cpu()[:, 6],
                "x_neg_hat_pred": x_neg_hat_pred.cpu()[:, 6],
            })

            # Track original and transported images for enrichment calculation
            original_images.append(x_pos.cpu())
            transported_images.append(x_neg_hat.cpu())
    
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

    # Calculate enrichment score
    original_images = torch.cat(original_images)
    transported_images = torch.cat(transported_images)
    enrichment_score = compute_generated_knn_enrichment(transported_images.view(transported_images.size(0), -1).numpy(), original_images.view(original_images.size(0), -1).numpy())
    df["enrichment"] = enrichment_score["enrichment"]
    df["baseline"] = enrichment_score["baseline"]
    df["excess"] = enrichment_score["excess"]

    # Calculate the total transport cost between original and transported images
    transport_cost = torch.sum((x_neg_hat - x_pos.cuda()) ** 2, dim=(1, 2, 3)).mean().item()
    df["transport_cost"] = transport_cost

    return df

class Predictor:
    def __init__(self, n=10000):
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

    def predict(self, paths, reverse=False, model_type="straight"):

        T = load_ot_models(paths["forward_path"], self.model, model_type=model_type)
        df = get_predictions(self.model, T, self.negative_loader if reverse else self.positive_loader, self.chexnet_transform)
        return df
    
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Predictor for CheXNet with OT maps")
    parser.add_argument("--model_type", type=str, default="straight", choices=["straight", "neural", "icnn"], help="Type of OT model to load")
    parser.add_argument("--n", type=int, default=10000, help="Number of samples to use from each class for prediction")
    parser.add_argument("--save_dir", type=str, default="predictions", help="Directory to save predictions CSV files")
    args = parser.parse_args()

    forward_string = "straight_OT_G_f" if args.model_type == "straight" else ("neural_OT_T" if args.model_type == "neural" else "ICNN_f")
    reverse_string = "straight_OT_G_g" if args.model_type == "straight" else ("neural_OT_reverse_T" if args.model_type == "neural" else "ICNN_reverse_f")

    predictor = Predictor(args.n)
    base_path = "saved_models"
    os.makedirs(args.save_dir, exist_ok=True)
    pred_dirs = [x for x in os.listdir(base_path) if forward_string in x]
    for d in pred_dirs:
        g_f_path = os.path.join(base_path, d)
        model_name = d.split("final_")[1].split(".pth")[0]
        print(f"Evaluating model: {model_name}")
        df = predictor.predict({"forward_path": g_f_path}, model_type=args.model_type)
        df.to_csv(f"{args.save_dir}/{args.model_type}_{model_name}.csv", index=False)

    pred_dirs = [x for x in os.listdir(base_path) if reverse_string in x]
    for d in pred_dirs:
        g_f_path = os.path.join(base_path, d)
        model_name = d.split("final_")[1].split(".pth")[0]
        print(f"Evaluating model: {model_name}")
        df = predictor.predict({"forward_path": g_f_path}, reverse=True, model_type=args.model_type)
        df.to_csv(f"{args.save_dir}/{args.model_type}_{model_name}_reverse_predictions.csv", index=False)