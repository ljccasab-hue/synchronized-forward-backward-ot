import torch
from datasets import make_celeba_attribute_loaders, collect_fixed_images
from datasets import visualize_cycle, visualize_mccann_interpolation, visualize_source_and_target, plot_loss_curves
from datasets import save_checkpoint, load_checkpoint, save_training_log, load_training_log
from solvers.solvers import BarycenterFlowSolver, get_schedules, load_config
from itertools import cycle
from tqdm import tqdm
import argparse
import os
import time

CONFIG_PATH = "configs/models/celeba-ot.yaml"

# =========================================================
# CelebA Experiment
# =========================================================
def run_celeba_experiment(task, resume_path=None):
    cfg = load_config(CONFIG_PATH)

    assert task in cfg["tasks"], f"Unknown task '{task}', choose from {list(cfg['tasks'].keys())}"
    task_cfg = cfg["tasks"][task]
    attribute = task_cfg["attribute"]
    x0_label = task_cfg["x0_label"]
    x1_label = task_cfg["x1_label"]

    SAVE_DIR = task_cfg["save_dir"]
    CHECKPOINT_DIR = os.path.join(SAVE_DIR, "checkpoints")
    LOG_PATH = os.path.join(SAVE_DIR, "training_log.json")
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"\n=== Running Experiment: CelebA ({x0_label} -> {x1_label}) ===")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    BATCH_SIZE = cfg['training']['batch_size']
    EPOCHS     = cfg['training']['epochs']
    IMG_SIZE   = cfg['training']['img_size']

    loader_x0, loader_x1 = make_celeba_attribute_loaders(
        attribute=attribute,
        root="./datasets", batch_size=BATCH_SIZE, num_workers=0,
        img_size=IMG_SIZE, split="train"
    )

    # fixed evaluation set: first 50 images from the x0 class
    loader_x0_eval, _ = make_celeba_attribute_loaders(
        attribute=attribute,
        root="./datasets", batch_size=50, num_workers=0,
        img_size=IMG_SIZE, split="train", shuffle=False
    )
    fixed_x0 = collect_fixed_images(loader_x0_eval, n=50, device=device)
    print(f"Fixed {x0_label} eval set: {fixed_x0.shape}")

    solver = BarycenterFlowSolver(device, cfg)

    start_epoch = 0
    if resume_path and os.path.isfile(resume_path):
        start_epoch = load_checkpoint(solver, resume_path, device)
    elif resume_path:
        print(f"  [ckpt] Warning: {resume_path} not found, starting from scratch.")

    # =====================================================
    # Initialize / resume training history
    # =====================================================
    empty_history = {
        "epoch": [],
        "G": [],
        "D": [],
        "OT": [],
        "Transport": [],
        "training_time_hours": [],
    }

    if start_epoch > 0 and os.path.isfile(LOG_PATH):
        history = load_training_log(LOG_PATH)
        n_keep = sum(
            int(ep) <= start_epoch
            for ep in history.get("epoch", [])
        )

        for key in empty_history:
            history.setdefault(key, [])
            history[key] = history[key][:n_keep]

        print(
            f"  [log] Loaded {len(history['epoch'])} epochs "
            f"from {LOG_PATH}"
        )

    else:
        history = {key: [] for key in empty_history}

        if start_epoch > 0:
            print(
                f"  [log] Warning: {LOG_PATH} not found. "
                "Previous loss history and training time are unavailable."
            )

    steps = len(loader_x1)
    # Resume previously accumulated training time
    if history["training_time_hours"]:
        previous_hours = history["training_time_hours"][-1]
    else:
        previous_hours = 0.0

    training_start = time.perf_counter()
    
    epoch_pbar = tqdm(range(start_epoch, EPOCHS), desc="Training", unit="epoch")

    for epoch in epoch_pbar:
        solver.G_f.train()
        solver.G_g.train()
        g_loss_acc, d_loss_acc, ot_loss_acc, transport_acc = 0, 0, 0, 0

        for (x0_batch, _), (x1_batch, _) in zip(cycle(loader_x0), loader_x1):
            x0_clean = x0_batch.to(device)
            x1_clean = x1_batch.to(device)

            lambdas = get_schedules(epoch, cfg)
            weights = lambdas[0:3]

            lg, ld, lot= solver.train_step(x0_clean, x1_clean, weights)

            with torch.no_grad():
                transport_cost = ((solver.G_f(x0_clean) - x0_clean) ** 2).sum(dim=[1, 2, 3]).mean()
            transport_acc += transport_cost.item()

            g_loss_acc += lg
            d_loss_acc += ld
            ot_loss_acc += lot
        # =================================================
        # Update and save log
        # =================================================
        epoch_g = g_loss_acc / steps
        epoch_d = d_loss_acc / steps
        epoch_ot = ot_loss_acc / steps
        epoch_transport = transport_acc / steps

        if device.type == "cuda":
            torch.cuda.synchronize()

        training_hours = (
            previous_hours
            + (time.perf_counter() - training_start) / 3600
        )
        history["epoch"].append(epoch + 1)
        history["G"].append(float(epoch_g))
        history["D"].append(float(epoch_d))
        history["OT"].append(float(epoch_ot))
        history["Transport"].append(float(epoch_transport))
        history["training_time_hours"].append(float(training_hours))
        save_training_log(history, LOG_PATH)

        epoch_pbar.set_postfix({
            "G": f"{epoch_g:.3f}",
            "D": f"{epoch_d:.3f}",
            "OT": f"{epoch_ot:.3f}",
            "T": f"{epoch_transport:.3f}",
            "hours": f"{training_hours:.2f}",
        })

        if (epoch + 1) % 5 == 0:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"ckpt_ep{epoch+1:04d}.pt")
            save_checkpoint(solver, epoch, ckpt_path)

        if (epoch + 1) % 10 == 0:
            solver.G_f.eval()
            solver.G_g.eval()
            # -------------------------
            # 2) cycle maps
            # -------------------------
            visualize_cycle(
                solver.G_f, solver.G_g,
                x0_clean.to(device),
                n_show=10,
                title=f"Cycle_x0_f(x0)_g(f(x0))_ep{epoch+1}",
                row1_label=f"{x0_label} $x_{{0}}$",
                row2_label=f"{x1_label}? $G_f(x_{{0}})$",
                row3_label=f"{x0_label} rec $G_g(G_f(x_{{0}}))$"
            )
            visualize_cycle(
                solver.G_g, solver.G_f,
                x1_clean.to(device),
                n_show=10,
                title=f"Cycle_x1_g(x1)_f(g(x1))_ep{epoch+1}",
                row1_label=f"{x1_label} $x_{{1}}$",
                row2_label=f"{x0_label}? $G_g(x_{{1}})$",
                row3_label=f"{x1_label} rec $G_f(G_g(x_{{1}}))$"
            )
            visualize_source_and_target(
                solver.G_f, fixed_x0,
                n_show=50,
                title=f"Fixed50_src_tgt_ep{epoch+1}",
                row1_label=f"{x0_label} $x_0$",
                row2_label=f"{x1_label} $G_f(x_0)$",
                ncols=10
            )
    final_path = os.path.join(CHECKPOINT_DIR, "final_model.pt")
    save_checkpoint(solver, EPOCHS - 1, final_path)

    
    plot_loss_curves(history, "results/celeba/")
    
    solver.G_f.eval()
    solver.G_g.eval()

    x0_batch, _ = next(iter(loader_x0))
    x1_batch, _ = next(iter(loader_x1))
    x0 = x0_batch.to(device)
    x1 = x1_batch.to(device)

    # -------------------------
    # McCann Interpolation
    # -------------------------
    for lam in [0.5]:
        visualize_mccann_interpolation(
            solver.G_f, x0,
            n_show=10,
            lam=lam,
            title=f"McCann_interp_{x0_label}_to_{x1_label}_lam{lam}"
        )
        visualize_mccann_interpolation(
            solver.G_g, x1,
            n_show=10,
            lam=lam,
            title=f"McCann_interp_{x1_label}_to_{x0_label}_lam{lam}"
        )

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="gender",
                        choices=["gender", "smiling"],
                        help="Which task to run: 'gender' (female<->male) or 'smiling' (nonsmiling<->smiling)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a checkpoint to resume training from")
    args = parser.parse_args()

    run_celeba_experiment(task=args.task, resume_path=args.resume)