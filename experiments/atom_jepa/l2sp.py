# L2-SP alpha testing

import subprocess
import os

# The L2-SP alphas to test and saving the results

alphas = [0, 0.01, 0.1, 1]

beta = 0.01

tasks = ["regression", "classification"]

# We test every L2-SP alpha

for alpha in alphas:
    for task in tasks:

        # batch sizes we found as the best ones for reg and class
        if task == "regression":
            batch_size = 8
        else:
            batch_size = 32

        print(f"\n Testing {task}: L2-SP alpha: {alpha}\n")

        run_dir = f"runs/{task}/atom_jepa/l2sp_alpha_{alpha}"

        #setting
        env = os.environ.copy()
        env["MODEL"] = "atom_jepa"
        env["TASK"] = task
        # we do + because alpga and beta are new params
        env["OVERRIDES"] = (f"+train.alpha={alpha} " f"+train.beta={beta} " f"train.weight_decay=0 "
                            f"model.encoder_lr=1e-5 " f"model.readout_lr=1e-3 " f"model.freeze_encoder=false "
                            f"readout.type=mlp " f"readout.hidden_dim=512 " f"readout.num_layers=3 "
                            f"readout.dropout=0.1 " f"train.batch_size={batch_size} " f"train.epochs=15 "
                            f"hydra.run.dir={run_dir}")

        #hpc job

        with open("finetune_l2sp.sh") as script:
            subprocess.run(["bsub", "-J", f"{task}_l2sp_alpha_{alpha}", "-env", "all"], stdin=script, env=env, check=True)