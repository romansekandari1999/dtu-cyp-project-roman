# we generate the conformers using prepare_data.py

from prepare_data import conformer
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

if __name__ == "__main__":

    datasets = []
    # val and test sets for reg and class task
    for task in ["regression", "classification"]:
        for split in ["val", "test"]:
            datasets.append(pd.read_csv(f"data/{task}/{split}.csv"))

    # we then need to combine the daasets and remove the repeated duplicate molecules
    # else we would just have conformers with the same molecules
    dataset = pd.concat(datasets).drop_duplicates("key")

    # i want to check 10 conformers, i already have for seed 42, so 9 more
    for i in range(1, 10):
        folder = Path(f"data10/conformers_{i}")
        folder.mkdir(parents=True, exist_ok=True)

        # we just change the seeds and use 8 cpu workers, and call the conformer function for eacg molecule
        work = [(r.key, r.SMILES, str(folder), 42+i) for r in dataset.itertuples()]

        with ProcessPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(conformer, work))

        # save the keys and errors
        report = pd.DataFrame(results, columns=["key", "errors"])
        # save gen results
        report.to_csv(f"data10/conformer_report_{i}.csv", index=False)
        print(f"Done with conformer number: {i+1}/10", flush=True)