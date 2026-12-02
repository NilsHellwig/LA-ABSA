"""
LA-ABSA trainer module: fine-tune DLO, Paraphrase (T5-base) and LLaMA-3.1-8B (LoRA) on the
0/10/50 few-shot examples plus the LLM-annotated training examples.

Output: _out_fine_tunings/01_llm_annotate_train/{method}_full_{task}_{n_few_shot}_{dataset}_{seed}.json
(LLaMA results are not reported in the paper.)
Run from the repository root: python 02_trainer/01_train_llm_annotations.py
"""
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO_ROOT, "absa_core"))

from dataloader import DataLoader
from helper import clean_up, create_output_directory
from trainer import train_dlo, train_llm, train_paraphrase

OUTPUT_DIR = os.path.join(REPO_ROOT, "_out_fine_tunings", "01_llm_annotate_train")
LLM_NAME = "Meta-Llama-3.1-8B-Instruct-bnb-4bit"
LLM_METHOD = f"llm_{LLM_NAME}"

dataloader = DataLoader()


def train(ml_method, train_ds, test_ds, seed, ds_name, task, cond_name, measure_performance):
    """measure_performance: train a single epoch (LLaMA: on half of the training data) for the time/energy analysis."""
    epochs = {"num_train_epochs": 1} if measure_performance else {}

    if ml_method == LLM_METHOD:
        if measure_performance:
            scores = train_llm(train_ds=train_ds[:int(len(train_ds) / 2)], test_ds=test_ds, seed=seed, dataset=ds_name,
                               task=task, model_name_or_path=LLM_NAME, cond_name=cond_name, **epochs)
        else:
            unique_aspect_categories = sorted({
                aspect["aspect_category"]
                for entry in dataloader.load_data(name=ds_name, data_type="all", target=task)
                for aspect in entry["aspects"]
            })
            scores = train_llm(train_ds=train_ds, test_ds=test_ds, seed=seed, dataset=ds_name, task=task,
                               model_name_or_path=LLM_NAME, cond_name=cond_name,
                               unique_aspect_categories=unique_aspect_categories)
        clean_up(output_directory=f"./{cond_name}")
        if os.path.exists(f"{cond_name}_res.json"):
            os.remove(f"{cond_name}_res.json")
        return scores

    if ml_method == "paraphrase":
        return train_paraphrase(train_ds=train_ds, test_ds=test_ds, seed=seed, dataset=ds_name, task=task, **epochs)
    if ml_method == "dlo":
        return train_dlo(train_ds=train_ds, test_ds=test_ds, seed=seed, dataset=ds_name, task=task, **epochs)
    raise ValueError(f"Unknown method: {ml_method}")


def main(ml_methods=(LLM_METHOD, "dlo", "paraphrase"), measure_performance=False):
    suffix = "_PERFORMANCE" if measure_performance else ""
    for ml_method in ml_methods:
        for seed in range(5):
            for ds_name in ["rest16", "hotels", "rest15", "flightabsa", "coursera"]:
                for fs_num in [50, 10, 0]:
                    for task in ["tasd", "asqp"]:
                        n_llm_examples = "full"
                        cond_name = f"{ml_method}_{n_llm_examples}_{task}_{fs_num}_{ds_name}_{seed}{suffix}"
                        filename = os.path.join(OUTPUT_DIR, f"{cond_name}.json")
                        if os.path.exists(filename):
                            print(f"File {filename} already exists. Skipping.")
                            continue

                        train_ds = dataloader.load_data(ds_name, "train", cv=False, target=task, fs_num=fs_num,
                                                        fs_ann_mode=True, n_ann_examples=n_llm_examples)
                        test_ds = dataloader.load_data(ds_name, "test", cv=False, target=task)
                        print("Task:", task, "Dataset:", ds_name, "Seed:", seed, "ML-Method:", ml_method,
                              "FS-Num:", fs_num, "len(train_ds)", len(train_ds), "len(test_ds)", len(test_ds),
                              "n_llm_examples", n_llm_examples)

                        clean_up()
                        create_output_directory()
                        scores = train(ml_method, train_ds, test_ds, seed, ds_name, task, cond_name, measure_performance)

                        os.makedirs(OUTPUT_DIR, exist_ok=True)
                        with open(filename, "w", encoding="utf-8") as json_file:
                            json.dump(scores, json_file, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()
