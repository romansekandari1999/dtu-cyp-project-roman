# Atom-JEPA predictions and enzyme specific results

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
output_directory = Path("experiments/results/atom_jepa/final_predictions")
output_directory.mkdir(parents=True, exist_ok=True)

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
    seed_pred = {"val": [], "test": []}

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

                # Eval singel and multiple conformers performances
                if i == 0 or i == num_conformers -1:

                    average = np.mean(predictions, axis=0)
                    score = metrics(dataset, average, targets, task)

                    # we save the performance for each enzyme
                    for target in targets:
                        result = {"seed": seed, "split": split, "conformers": i+1,
                                        "enzyme": target}
                        # we update the result with the current enzyme
                        result.update(score[target])
                        results.append(result)

                    # saving the preds using the most optimal amount of conformers
                    if i == num_conformers -1:
                        seed_pred[split].append(average)
                        output = dataset[["SMILES", "Molecule_Name"]].copy()
                        output[targets] = average
                        output.to_csv(output_directory / f"{task}_{split}_seed_{seed}.csv", index=False)

                        print(f"{task}, seed {seed}, {split}, " f"{i+1} conformers: {score[metric]}", flush=True)

    # sacing individual enzyme results
    pd.DataFrame(results).to_csv(output_directory / f"{task}_enzyme_results.csv", index=False)

    # the average preds across the 3 tested seeds 42, 43, 44
    for split in splits:
        dataset = pd.read_csv(f"data/{task}/{split}.csv")
        average = np.mean(seed_pred[split], axis=0)
        output = dataset[["SMILES", "Molecule_Name"]].copy()
        output[targets] = average
        output.to_csv(output_directory / f"{task}_{split}_average.csv", index=False)