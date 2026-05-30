import torch
import anndata
from pathlib import Path
from data.cell import load_cell_data
from solvers.solvers_cell import BarycenterFlowSolver
from utils.experiment import prepare
from absl import flags
import sys

FLAGS = flags.FLAGS
flags.DEFINE_multi_string("config", "", "Path to config")
flags.DEFINE_string("exp_group", "cellot_exps", "Name of experiment.")
flags.DEFINE_string("online", "offline", "Run experiment online or offline.")
flags.DEFINE_boolean("restart", False, "Delete cache.")
flags.DEFINE_boolean("debug", False, "Debug mode.")
flags.DEFINE_boolean("dry", False, "Dry mode.")
flags.DEFINE_boolean("verbose", False, "Run in verbose mode.")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载 config 和数据
config, outdir = prepare(sys.argv)

loader, model_kwargs = load_cell_data(config, include_model_kwargs=True)

# 初始化 solver
solver = BarycenterFlowSolver(device, config, input_dim=model_kwargs['input_dim'])

# 加载 final 模型
ckpt = torch.load(outdir / 'model_final.pt', map_location=device)
solver.G_f.load_state_dict(ckpt['G_f'])
solver.G_f.eval()

# 预测
data = load_cell_data(config, return_as='anndata')
source_data = data[data.obs['transport'] == 'source'].copy()
inputs = torch.tensor(source_data.X, dtype=torch.float32).to(device)

with torch.no_grad():
    preds = solver.G_f(inputs).cpu().numpy()

pred_adata = anndata.AnnData(preds, obs=source_data.obs.copy())
pred_adata.write(outdir / 'predictions_final.h5ad')
print(f"Saved final model predictions to: {outdir / 'predictions_final.h5ad'}")