# Atom-JEPA final model for reproducing previous results

import subprocess
import os

tasks = ["regression", "classification"]
seeds = [43, 44]


for task in tasks:

    # best configs from the report

    if task == "regression":
        hidden_dim = 512
        dropout = 0.1
        weight_decay = 1e-3
        batch_size = 8
    else:
        hidden_dim = 512
        dropout = 0.1
        weight_decay = 1e-4
        batch_size = 32
    
    for seed in seeds:
        print(f"\n Training atom jepa model task: {task} \n")

        run_dir = f"runs/{task}/atom_jepa/final_seed_{seed}"

        #setting
        env = os.environ.copy()
        env["MODEL"] = "atom_jepa"
        env["TASK"] = task

        # overrides
        env["OVERRIDES"] = (f"model.encoder_lr=1e-5 " f"model.readout_lr=1e-3 " f"model.freeze_encoder=false "
                            f"readout.type=mlp " f"readout.hidden_dim={hidden_dim} " f"readout.num_layers=3 "
                            f"readout.dropout={dropout} " f"train.weight_decay={weight_decay} " f"train.batch_size={batch_size} "
                            f"train.epochs=15 " f"seed={seed} " f"hydra.run.dir={run_dir}") 

        #hpc job
        with open("finetune.sh") as script:
            subprocess.run(["bsub", "-J", f"{task}_aj_seed_{seed}", "-env", "all"], stdin=script, env=env, check=True)