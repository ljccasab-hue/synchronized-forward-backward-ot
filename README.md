# Installation
To setup the corresponding `conda` environment run:
```bash
conda create --name otflow python=3.9.25
conda activate otflow

conda update -n base -c defaults conda
pip install --upgrade pip
```
Install requirements and dependencies via:
```
pip install -r requirements.txt
```

# Datasets
You can download the preprocessed cell data [here](https://drive.google.com/file/d/1_bMf9B52cQ_EobzueqnwIDa69Vo9RkJF/view?usp=sharing). Unzip the datasets
```bash
unzip datasets.zip
```

MNIST

CelebA


# Run the experiments:
Swiss Roll:
    python main_2d.py

MNIST Digit transfer (0-4) to (5-9):
    python main_mnist.py

Celeba:
    Training:
        python main_celeba.py --task gender
        python main_celeba.py --task smiling

    Evaluation:
        python evaluate_celeba.py


Cell:
    Training: e.g. task: 4i, drug: trametinib
        python main_cell.py --outdir ./results/4i/drug-trametinib --config ./configs/models/cellotflow.yaml --config ./configs/tasks/4i.yaml --config.data.target trametinib

    Evaluation:
        python evaluate_predictions.py --outdir ./results/4i/drug-trametinib --data_path ./datasets/cell/4i/8h.h5ad --target trametinib

    UMAP Visualization:
        python visualize_predictions.py --outdir ./results/4i/drug-trametinib --data_path ./datasets/cell/4i/8h.h5ad --target trametinib

Cycle Ablation:
    python cycle_ablation.py
