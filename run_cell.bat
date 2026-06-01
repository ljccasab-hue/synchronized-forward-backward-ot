@echo off

python main_cell.py ^
  --outdir ./results/4i/drug-trametinib ^
  --config ./configs/models/cellotflow.yaml ^
  --config ./configs/tasks/4i.yaml ^
  --config.data.target trametinib