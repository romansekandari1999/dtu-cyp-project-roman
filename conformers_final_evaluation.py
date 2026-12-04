# final eval of atom jepa across 3 seeds

from finetune import predict, metrics
from models import MODELS
from prepare_data import REG, CLS
from omegaconf import OmegaConf
from pathlib import Path
import torch
import pandas as pd
import numpy as np

tasks = ["regression", "classification"]
seeds = [42, 43, 44]
splits = ["val", "test"]

for task in tasks:

    # we choose the found best models
    if task == "regression":
        OG_run = "weight_decay_0.001"
        targets = REG
        metric = "macro_ST-RAE"
        num_conformers = 3
    else: 
        OG_run = "batch_size_32"
        targets = CLS
        metric = "macro_MCC"
        num_conformers = 5

    results = []

    for seed in seeds:
        if seed == 42:
            run_dir = Path(f"runs/{task}/atom_jepa/{OG_run}")
        else: 
            run_dir = Path(f"runs/{task}/atom_jepa/final_seed_{seed}")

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

        for split in splits:
            # val and test data load
            dataset = pd.read_csv(f"data/{task}/{split}.csv")

            predictions = []

            for i in range(num_conformers):

                if i == 0:
                    model.folder = Path("data/conformers")
                else:
                    model.folder = Path(f"data10/conformers_{i}")

                # val molecules
                loader = model.loader(dataset, targets, cfg.train.batch_size)

                # the predict functions
                pred = predict(model, loader, task, mean, std)
                predictions.append(pred)

                # we evaluate the og and optimal confomrers
                if i == 0 or i == num_conformers - 1:

                    # mean from all conformers
                    average = np.mean(predictions, axis=0)

                    # performance
                    score = metrics(dataset, average, targets, task)

                    # save conformers and their socres
                    results.append({"seed": seed, "split": split, "conformers": i+1, metric: score[metric]})

                    print(f"{task}, seed {seed}, {split}, " f"{i+1} conformers: {score[metric]}", flush=True)

            pd.DataFrame(results).to_csv(f"experiments/results/atom_jepa/final_{task}_results.csv", index=False)

    # calc mean and std across seeds

    stats = pd.DataFrame(results).groupby(["split", "conformers"])[metric].agg(["mean", "std"])
    stats.to_csv(f"experiments/results/atom_jepa/final_{task}_statistics.csv")

    print(stats)