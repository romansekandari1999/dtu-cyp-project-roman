# freezing and readout testing

import subprocess
import os

# The learning rates to test and saving the results

configurations = [("true", "mlp"), ("false", "linear"), ("true", "linear")]

tasks = ["regression", "classification"]

# We test every learning rate

for freeze_encoder, readout in configurations:
    for task in tasks:

        print(f"\n Testing {task}: freeze encoder: {freeze_encoder}, readout: {readout} \n")

        run_dir = f"runs/{task}/atom_jepa/freeze_{freeze_encoder}_{readout}"

        #setting
        env = os.environ.copy()
        env["MODEL"] = "atom_jepa"
        env["TASK"] = task
        env["OVERRIDES"] = (f"model.freeze_encoder={freeze_encoder} " f"readout={readout} " f"train.epochs=15 " f"hydra.run.dir={run_dir}")

        #hpc job

        with open("finetune.sh") as script:
             subprocess.run(["bsub", "-J", f"{task}_freeze_{freeze_encoder}_{readout}", "-env", "all"], stdin=script, env=env, check=True)