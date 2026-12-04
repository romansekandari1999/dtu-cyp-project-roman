# Mol-JEPA final model for reproducing previous results

import subprocess
import os

tasks = ["regression", "classification"]


for task in tasks:

    # best configs from the report

    if task == "regression":
        hidden_dim = 64
        dropout = 0.5
        weight_decay = 1e-4
    else:
        hidden_dim = 512
        dropout = 0.1
        weight_decay = 1e-5

    print(f"\n Training mol jepa model task: {task} \n")

    run_dir = f"runs/{task}/mol_jepa/final_model"

    #setting
    env = os.environ.copy()
    env["MODEL"] = "mol_jepa"
    env["TASK"] = task

    # overrides
    env["OVERRIDES"] = (f"model.readout_input_dim=512 " f"model.readout_lr=1e-3 " f"model.freeze_encoder=true "
                        f"readout.type=mlp " f"readout.hidden_dim={hidden_dim} " f"readout.num_layers=3 "
                        f"readout.dropout={dropout} " f"train.weight_decay={weight_decay} " f"train.batch_size=8 "
                        f"train.epochs=20 " f"hydra.run.dir={run_dir}") 

    #hpc job
    with open("finetune.sh") as script:
        subprocess.run(["bsub", "-J", f"{task}_mj_final", "-env", "all"], stdin=script, env=env, check=True)