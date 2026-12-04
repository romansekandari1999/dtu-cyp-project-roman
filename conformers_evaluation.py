# eval of atom-jepa with 10 conformers

from finetune import predict, metrics
from models import MODELS
from prepare_data import REG, CLS
from omegaconf import OmegaConf
from pathlib import Path
import torch
import pandas as pd
import numpy as np

tasks = ["regression", "classification"]

for task in tasks:

    # we choose the found best models
    if task == "regression":
        run_dir = Path("runs/regression/atom_jepa/weight_decay_0.001")
        targets = REG
        metric = "macro_ST-RAE"
    else: 
        run_dir = Path("runs/classification/atom_jepa/batch_size_32")
        targets = CLS
        metric = "macro_MCC"

    # laod checkpoint weights and configs
    checkpoint = torch.load(run_dir/"best.pt", map_location="cpu", weights_only=True)

    # we reuse the configs from training
    cfg = OmegaConf.create(checkpoint["config"])

    # init atom jepa model
    model = MODELS[cfg.model.type](cfg.model, cfg.readout, len(targets), Path("data"), "cuda")

    # load trainied weights
    model.load_state_dict(checkpoint["model"])

    # the original mean and std
    mean = checkpoint["mean"].to(model.device)
    std = checkpoint["std"].to(model.device)

    # we onlu want val data
    val = pd.read_csv(f"data/{task}/val.csv")

    predictions = []
    results = []

    # now we can eval the conformers

    for i in range(10):

        # we did already have it for seed 42
        if i == 0:
            model.folder = Path("data/conformers")
        else:
            model.folder = Path(f"data10/conformers_{i}")

        # val molecules
        loader = model.loader(val, targets, cfg.train.batch_size)

        # the predict functions
        pred = predict(model, loader, task, mean, std)
        predictions.append(pred)

        # mean from all conformers
        average = np.mean(predictions, axis=0)

        # performance
        score = metrics(val, average, targets, task)

        # save conformers and their socres
        results.append({"conformers": i+1, metric: score[metric]})

        print(f"{task}: {i+1} conformers, {metric}: {score[metric]}", flush=True)

        pd.DataFrame(results).to_csv(f"experiments/results/atom_jepa/conformer_{task}_results.csv", index=False)