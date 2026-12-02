"""
EDA baseline: fine-tune DLO and Paraphrase on the 10/50 few-shot examples plus 2, 5, 10 or 15
EDA augmentations per example (01_create_annotated_examples/02_eda_few_shot_augmenter.py).

Output: _out_fine_tunings/03_traditional_augmentation/{method}_eda_{n_aug}_{task}_{n_few_shot}_{dataset}_{seed}.json
Run from the repository root: python 02_trainer/03_train_traditional_augmentation.py
"""
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO_ROOT, "absa_core"))

from dataloader import DataLoader
from helper import clean_up, create_output_directory
from trainer import train_dlo, train_paraphrase

OUTPUT_DIR = os.path.join(REPO_ROOT, "_out_fine_tunings", "03_traditional_augmentation")
TRAIN_FUNCTIONS = {"dlo": train_dlo, "paraphrase": train_paraphrase}

dataloader = DataLoader()

for seed in range(5):
    for ds_name in ["rest16", "hotels", "rest15", "flightabsa", "coursera"]:
        for fs_num in [10, 50]:
            for task in ["tasd", "asqp"]:
                for n_aug in [2, 5, 10, 15]:
                    for aug_method in ["eda"]:
                        for ml_method in ["dlo", "paraphrase"]:
                            cond_name = f"{ml_method}_{aug_method}_{n_aug}_{task}_{fs_num}_{ds_name}_{seed}"
                            filename = os.path.join(OUTPUT_DIR, f"{cond_name}.json")
                            if os.path.exists(filename):
                                print(f"File {filename} already exists. Skipping.")
                                continue

                            train_ds = dataloader.load_data(ds_name, "train", cv=False, target=task, fs_num=fs_num,
                                                            aug_mode=True, aug_method=aug_method, n_ann_examples=n_aug)
                            test_ds = dataloader.load_data(ds_name, "test", cv=False, target=task)
                            print("Task:", task, "Dataset:", ds_name, "Seed:", seed, "ML-Method:", ml_method,
                                  "FS-Num:", fs_num, "len(train_ds)", len(train_ds), "len(test_ds)", len(test_ds),
                                  "n_aug", n_aug, "aug_method", aug_method)

                            clean_up()
                            create_output_directory()
                            scores = TRAIN_FUNCTIONS[ml_method](train_ds=train_ds, test_ds=test_ds, seed=seed,
                                                                dataset=ds_name, task=task)

                            os.makedirs(OUTPUT_DIR, exist_ok=True)
                            with open(filename, "w", encoding="utf-8") as json_file:
                                json.dump(scores, json_file, ensure_ascii=False, indent=4)
