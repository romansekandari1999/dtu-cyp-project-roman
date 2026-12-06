# enzyme specific results for the 3 models

from pathlib import Path
import pandas as pd
import numpy as np
import json

results = []

output_directory = Path("experiments/results/enzyme")
output_directory.mkdir(parents=True, exist_ok=True)


for task in ["regression", "classification"]:

    metric = "ST-RAE" if task == "regression" else "MCC"

    # the atom jepa enzyme results
    atomjepa_res = pd.read_csv(f"experiments/results/atom_jepa/final_predictions/{task}_enzyme_results.csv")
    atomjepa_res["model"] = "atom_jepa_" + atomjepa_res["conformers"].astype(str) + "_conformers"
    atomjepa_res = atomjepa_res.rename(columns={"seed": "run", metric: "score"})

    # missing score and duplicate check
    if atomjepa_res["score"].isna().any() or atomjepa_res.duplicated(["model", "run", "split", "enzyme"]).any():
        raise ValueError(f"not valid atom jepa ressults: {task}")

    # the atom jepa macro results
    atom_macro = pd.read_csv(f"experiments/results/atom_jepa/final_{task}_results.csv")
    atom_macro["model"] = "atom_jepa_" + atom_macro["conformers"].astype(str) + "_conformers"
    atom_macro = atom_macro.rename(columns={"seed": "run", f"macro_{metric}": "score"})
    atom_macro["enzyme"] = "macro"

    # combine enzmyme and macro results
    columns = ["model", "run", "split", "enzyme", "score"]
    atomjepa_res = pd.concat([atomjepa_res[columns], atom_macro[columns]], ignore_index=True)

    # missing score and duplicate check
    if not np.isfinite(atomjepa_res["score"]).all() or atomjepa_res.duplicated(["model", "run", "split", "enzyme"]).any():
        raise ValueError(f"not valid atom jepa ressults: {task}")


    # lgbm and mol jepa runs
    runs = []

    for run in range(1,6):

        runs.append(("lightgbm", run, Path(f"final_models/lightgbm/{task}/run{run}")))
    runs.append(("mol_jepa", 42, Path(f"runs/{task}/mol_jepa/final_model")))

    model_results = []

    for model, run, path in runs:

        for split in ["val", "test"]:

            filename = "validation" if split == "val" else "test"
            scores = json.loads((path / f"{filename}_metrics.json").read_text())

            # and we get each individual enzymes score
            for enzyme in scores:
                if enzyme != f"macro_{metric}":
                    model_results.append({"model": model, "run": run, "split": split, "enzyme": enzyme, "score": scores[enzyme][metric]})

            # the macro scores we have
            model_results.append({"model": model, "run": run, "split": split, "enzyme": "macro", "score": scores[f"macro_{metric}"]})

    # combine the results from the 3 models
    combined_results = pd.concat([atomjepa_res, pd.DataFrame(model_results)], ignore_index=True)
    combined_results["task"] = task
    combined_results["metric"] = metric
    results.append(combined_results)

results = pd.concat(results, ignore_index=True)

if not np.isfinite(results["score"].to_numpy(dtype=float)).all():
    raise ValueError("missing scores")

results.to_csv(output_directory / "enzyme_results.csv", index=False)

# calc mean and std across the runs
stats = results.groupby(["task", "model", "split", "enzyme", "metric"])["score"].agg(["mean", "std", "count"]).reset_index()
stats.to_csv(output_directory / "enzyme_stats.csv", index=False)



