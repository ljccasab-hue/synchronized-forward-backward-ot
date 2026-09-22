# compute_fid_and_gender.py
import torch
import torch.nn as nn
import os
from torchvision.utils import save_image
from torchvision import transforms, models
from PIL import Image
from datasets import make_celeba_attribute_loaders
from solvers.solvers import BarycenterFlowSolver, load_config
from pytorch_fid import fid_score
from tqdm import tqdm
import numpy as np
from sklearn.neighbors import NearestNeighbors

# ── Configuration ─────────────────────────────────────
CKPT_PATH       = "results/celeba_gender/checkpoints/ckpt_ep0050.pt"
REAL_DIR        = "results/celeba/fid_tmp/real"
FAKE_DIR        = "results/celeba/fid_tmp/fake"
FAIRFACE_CKPT   = "results/celeba/fairface_model.pt"
N_IMAGES_FID    = 10000
N_IMAGES_CLF    = 5000
BATCH_SIZE      = 64
K_LIST          = [5, 10, 20, 50]
IMG_SIZE        = 224   # FairFace requires 224x224
# ──────────────────────────────────────────────────────

cfg    = load_config("configs/models/celeba-ot.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(REAL_DIR, exist_ok=True)
os.makedirs(FAKE_DIR, exist_ok=True)
os.makedirs("results/celeba", exist_ok=True)

# ── 1) Load transport model ────────────────────────────
solver = BarycenterFlowSolver(device, cfg)
ckpt   = torch.load(CKPT_PATH, map_location=device)
solver.G_f.load_state_dict(ckpt["G_f_state"])
solver.G_f.eval()
print(f"Model loaded from {CKPT_PATH}")
print(f"Device: {device}")

# ── 2) Load FairFace model ─────────────────────────────
# FairFace uses ResNet34, predicts: race(7) + gender(2) + age(9) = 18 outputs
# gender index: output[7] = male, output[8] = female

fairface = models.resnet34(weights=None)
fairface.fc = nn.Linear(fairface.fc.in_features, 18)
fairface.load_state_dict(torch.load(FAIRFACE_CKPT, map_location=device))
fairface = fairface.to(device)
fairface.eval()
print("FairFace model loaded.")

# FairFace preprocessing
fairface_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ── 3) Load data ───────────────────────────────────────
female_loader, male_loader = make_celeba_attribute_loaders(attribute="Male",
    root="./datasets", batch_size=BATCH_SIZE, num_workers=0,
    img_size=cfg["training"]["img_size"], split="train", shuffle=False
)

def compute_l2sq_transport_cost(model, loader):
    """
    Compute average per-sample squared L2 transport cost:
        E[ ||G_f(x) - x||_2^2 ]

    The tensor scale is the original model input scale, e.g. [-1, 1].
    """
    cost_sum = 0.0
    count = 0
    cost_list = []

    model.eval()

    with torch.no_grad():
        for x0, _ in tqdm(loader, desc="Computing L2^2 transport cost"):
            x0 = x0.to(device)
            fake = model(x0)

            # shape: (B,)
            batch_l2sq = (fake - x0).pow(2).view(x0.size(0), -1).sum(dim=1)

            cost_sum += batch_l2sq.sum().item()
            count += batch_l2sq.numel()
            cost_list.extend(batch_l2sq.detach().cpu().tolist())

    mean_cost = cost_sum / count
    return mean_cost, count, cost_list

# transport cost accumulator
transport_cost_sum = 0.0
transport_cost_count = 0
transport_cost_list = []


# ── 4) Generate and save images ────────────────────────
fake_tensors = []  # store first N_IMAGES_CLF for classification
source_female_tensors = []
real_male_tensors = []
idx = 0

with torch.no_grad():
    for (x0, _), (x1, _) in zip(female_loader, male_loader):
        if idx >= N_IMAGES_FID:
            break
        x0   = x0.to(device)
        x1   = x1.to(device)
        fake = solver.G_f(x0)   # female -> generated male


        for i in range(x0.shape[0]):
            if idx >= N_IMAGES_FID:
                break
            fake_path = f"{FAKE_DIR}/{idx:05d}.png"
            save_image(fake[i], fake_path,                    normalize=True, value_range=(-1, 1))
            save_image(x1[i],   f"{REAL_DIR}/{idx:05d}.png",  normalize=True, value_range=(-1, 1))
            if idx < N_IMAGES_CLF:
                source_female_tensors.append(x0[i].cpu())
                real_male_tensors.append(x1[i].cpu())
                fake_tensors.append(fake[i].cpu())
            idx += 1
        print(f"  Generating: {idx}/{N_IMAGES_FID}", end="\r")

print(f"\nSaved {idx} images -> real: {REAL_DIR}, fake: {FAKE_DIR}")

mean_l2sq_transport_cost, n_cost, transport_cost_list = compute_l2sq_transport_cost(
    solver.G_f,
    female_loader
)

print(f"\nL2^2 transport cost computed on {n_cost} samples.")
print(f"Per-sample L2^2 transport cost = {mean_l2sq_transport_cost:.4f}")


# ── 5) Compute FID ─────────────────────────────────────
print("\nComputing FID...")
fid = fid_score.calculate_fid_given_paths(
    [REAL_DIR, FAKE_DIR],
    batch_size=BATCH_SIZE,
    device=device,
    dims=2048,
    num_workers=0
)
print(f"FID = {fid:.4f}")

# ── 6) Gender classification with FairFace ─────────────
print(f"\nRunning FairFace gender classification on {len(fake_tensors)} images...")

# convert tensors [-1,1] -> PIL -> FairFace transform
def tensor_to_fairface(t):
    # t: (C, H, W), expected in [-1, 1]
    img_tensor = (t.detach().cpu() * 0.5 + 0.5).clamp(0.0, 1.0)
    img = transforms.ToPILImage()(img_tensor)
    return fairface_transform(img)

def extract_pixel_vectors(tensor_list):
    """
    Convert images into flattened pixel vectors for pixel-space kNN.
    """
    if len(tensor_list) == 0:
        raise ValueError("tensor_list must contain at least one image.")

    images = torch.stack(tensor_list, dim=0).float()
    pixel_vectors = images.reshape(images.size(0), -1)

    return pixel_vectors.cpu().numpy()

def compute_generated_knn_enrichment(transported_data, real_data, k=100):
    """
    Compute kNN enrichment between transported/generated samples and real target samples.

    combined reference set:
        transported/generated male + real male

    query:
        transported/generated male

    enrichment:
        fraction of top-k neighbors that are also transported/generated.
    """
    transported_data = np.asarray(transported_data)
    real_data = np.asarray(real_data)

    combined = np.vstack([transported_data, real_data])

    # 0 = transported/generated, 1 = real male
    labels = np.array(
        [0] * len(transported_data) +
        [1] * len(real_data)
    )

    # +1 because each transported sample is also in combined,
    # so its nearest neighbor is itself.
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

def compute_generated_knn_enrichment_multi_k(
    transported_images,
    real_images,
    k_list=(20, 50, 100),
):
    results = {}

    for k in k_list:
        results[k] = compute_generated_knn_enrichment(
            transported_data=transported_images,
            real_data=real_images,
            k=k,
        )

    return results

def classify_gender_fairface(tensor_list, name="images"):
    male_prob_list = []
    n_man, n_woman = 0, 0

    with torch.no_grad():
        for i in tqdm(range(0, len(tensor_list), BATCH_SIZE), desc=f"FairFace {name}"):
            batch = torch.stack([
                tensor_to_fairface(t) for t in tensor_list[i:i+BATCH_SIZE]
            ]).to(device)

            outputs = fairface(batch)
            gender_logits = outputs[:, 7:9]

            # Convert logits to gender probabilities
            gender_probs = torch.softmax(gender_logits, dim=1)

            # Probability of the male class
            male_probs = gender_probs[:, 0]
            male_prob_list.append(male_probs.cpu())

            preds = gender_logits.argmax(dim=1)

            n_man += (preds == 0).sum().item()
            n_woman += (preds == 1).sum().item()
    
    male_scores = torch.cat(male_prob_list, dim=0)
    total = n_man + n_woman

     # Population statistics over the evaluated images
    prediction_mean = male_scores.mean().item()
    prediction_std = male_scores.std(unbiased=False).item()

    male_rate = n_man / total
    female_rate = n_woman / total

    results = {
        "name": name,
        "n_images": total,
        "prediction_mean": prediction_mean,
        "prediction_std": prediction_std,
        "n_man": n_man,
        "n_woman": n_woman,
        "male_rate": male_rate,
        "female_rate": female_rate,
        "male_scores": male_scores.numpy(),
    }
    
    print(f"\nFairFace results for {name} ({total} images):")
    print(
        f"  Mean P(male) : "
        f"{prediction_mean:.4f}"
    )
    print(
        f"  Std  P(male) : "
        f"{prediction_std:.4f}"
    )
    print(f"  Predicted male   : {n_man:4d} ({n_man/total*100:.1f}%)")
    print(f"  Predicted female : {n_woman:4d} ({n_woman/total*100:.1f}%)")

    return results

src_female_stats = classify_gender_fairface(source_female_tensors, "source female")
target_male_stats = classify_gender_fairface(real_male_tensors, "real male")
fake_male_stats = classify_gender_fairface(fake_tensors, "generated male")

# ── 6b) Enrichment@k in FairFace feature space ─────────
print("\nComputing Enrichment@k...")

target_pixels = extract_pixel_vectors(real_male_tensors)
fake_pixels = extract_pixel_vectors(fake_tensors)

# ── 6c) Generated-vs-real kNN enrichment ───────────────
print("\nComputing generated-vs-real kNN enrichment...")

K_MIX_LIST = [10, 20, 50, 100]

mixing_results = compute_generated_knn_enrichment_multi_k(
    transported_images=fake_pixels,
    real_images=target_pixels,
    k_list=K_MIX_LIST,
)

print("\nGenerated-vs-real male kNN enrichment:")
for k in K_MIX_LIST:
    r = mixing_results[k]
    print(
        f"  k={k:<3d} | "
        f"generated-neighbor ratio = {r['enrichment']:.4f} | "
        f"baseline = {r['baseline']:.4f} | "
        f"excess = {r['excess']:+.4f}"
    )

# ── 7) Summary ─────────────────────────────────────────
print("\n" + "="*40)
print("Summary")
print("="*40)
print(f"  FID              : {fid:.4f}")
print(f"  L2^2 Cost        : {mean_l2sq_transport_cost:.4f}  ({n_cost} samples)")
print("\n" + "="*40)
print("FairFace classifier summary")
print("="*40)

print(
    f"{'Dataset':<28}"
    f"{'Mean P(male)':>15}"
    f"{'Std P(male)':>15}"
    f"{'Male rate':>12}"
)

print("-" * 40)
for stats in [
    src_female_stats,
    target_male_stats,
    fake_male_stats,
]:
    print(
        f"{stats['name']:<28}"
        f"{stats['prediction_mean']:>15.4f}"
        f"{stats['prediction_std']:>15.4f}"
        f"{stats['male_rate'] * 100:>11.1f}%"
    )
print("=" * 40)
for k in K_MIX_LIST:
    r = mixing_results[k]
    print(
        f"  k={k:<3d} | "
        f"generated-neighbor ratio = {r['enrichment']:.4f} | "
        f"baseline = {r['baseline']:.4f} | "
        f"excess = {r['excess']:+.4f}"
    )
print("="*40)