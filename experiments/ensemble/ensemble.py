# Ensemble of LightGBM, Atom_JEPA and Mol-Jepa

from finetune import metrics
from prepare_data import REG, CLS
from pathlib import Path
import pandas as pd
import numpy as np

# we look at the predictions and match them to the correct molecules

def load_predictions(path, dataset, targets, task):

    predictions = pd.read_csv(path)

    # we match preds to orignal data
    matches = dataset[["SMILES", "Molecule_Name"]].merge(predictions, on=["SMILES", "Molecule_Name"], how="left", validate="one_to_one")

    if len(predictions) != len(dataset):
        raise ValueError(f"datasets are different sizes: {path}")

    values = matches[targets].to_numpy()
    
    # check size for missing preds
    if not np.isfinite(values).all():
        raise ValueError(f"some predictions are missing or invalid: {path}")

    # all classification predictions has to be probabilities
    if task == "classification":
        if (values < 0).any() or (values > 1).any():
            raise ValueError(f"invalid class probablities: {path}")

    return  values

# collecting preds from the 3 models
def model_predictions(task, split, dataset, targets):

    filename = "validation" if split == "val" else "test"

    #lgbm preds
    lgbm_preds = []

    for run in range(1, 6):
        path = Path(f"final_models/lightgbm/{task}/run{run}/{filename}_predictions.csv")

        pred = load_predictions(path, dataset, targets, task)
        lgbm_preds.append(pred)

    # lgbm average runs
    lgbm = np.mean(lgbm_preds, axis=0)

    # we already average did the atom_jepa preds across 3 seeds
    path = Path(f"experiments/results/atom_jepa/final_predictions/{task}_{split}_average.csv")

    atom_jepa = load_predictions(path, dataset, targets, task)

    # Mol_JEPA preds from when we reproduced resuts
    path = Path(f"runs/{task}/mol_jepa/final_model/{filename}_predictions.csv")
    mol_jepa = load_predictions(path, dataset, targets, task)

    return {"lightgbm": lgbm, "atom_jepa": atom_jepa, "mol_jepa": mol_jepa}

tasks = ["regression", "classification"]


# the combinations of the models

ensembles = {"lgbm_atom": ["lightgbm", "atom_jepa"], 
             "lgbm_mol": ["lightgbm", "mol_jepa"], 
             "atom_mol": ["atom_jepa", "mol_jepa"],
             "all_models": ["lightgbm", "atom_jepa", "mol_jepa"]}

output_directory = Path("experiments/results/ensemble")
output_directory.mkdir(parents=True, exist_ok=True)

for task in tasks:

    if task == "regression":
        targets = REG
        metric = "macro_ST-RAE"
    else: 
        targets = CLS
        metric = "macro_MCC"

    results = []
    ensemble_scores = {}

    dataset = pd.read_csv(f"data/{task}/val.csv")
    predictions = model_predictions(task, "val", dataset, targets)

    for model in predictions:
        score = metrics(dataset, predictions[model], targets, task)
        results.append({"model": model, "split": "val", metric: score[metric]})

    # eval the ensemble combos
    for name, members in ensembles.items():
        
        #average pred from models
        average = np.mean([predictions[model] for model in members], axis=0)
        score = metrics(dataset, average, targets, task)
        ensemble_scores[name] = score[metric]
        results.append({"model": name, "split": "val", metric: score[metric]})


    if task == "regression":
        best = min(ensemble_scores, key=ensemble_scores.get) # reg
    else: 
        best = max(ensemble_scores, key=ensemble_scores.get) # class

    print(f"{task}: The best ensemble = {best}")
    print(f"Validation {metric}: {ensemble_scores[best]}")

    # saving the val preds from the best ensemble
    average = np.mean([predictions[model] for model in ensembles[best]], axis=0)
    output = dataset[["SMILES", "Molecule_Name"]].copy()
    output[targets] = average
    output.to_csv(output_directory / f"{task}_val_predictions.csv", index=False)   



    # the second investigation only uses test data
    dataset = pd.read_csv(f"data/{task}/test.csv")
    predictions = model_predictions(task, "test", dataset, targets)

    #average pred from models
    average = np.mean([predictions[model] for model in ensembles[best]], axis=0)
    score = metrics(dataset, average, targets, task)
    results.append({f"model": best, "split": "test", metric: score[metric]})

    print(f"test {metric}: {score[metric]}")
    
    for model in predictions:
        score = metrics(dataset, predictions[model], targets, task)
        results.append({"model": model, "split": "test", metric: score[metric]})

    output = dataset[["SMILES", "Molecule_Name"]].copy()
    output[targets] = average
    output.to_csv(output_directory / f"{task}_test_predictions.csv", index=False)

    # save all eval results
    pd.DataFrame(results).to_csv(output_directory / f"{task}_ensemble_results.csv", index=False)