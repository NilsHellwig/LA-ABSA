import ast
import json
import os

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.preprocessing import MultiLabelBinarizer

from helper import merge_aspect_lists

ABSA_CORE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(ABSA_CORE)
SYNTHETIC_EXAMPLES = os.path.join(REPO_ROOT, "_out_synthetic_examples")


class DataLoader:
    def __init__(self, base_path=os.path.join(ABSA_CORE, "datasets"), fs_path=os.path.join(ABSA_CORE, "fs_examples")):
        self.base_path = base_path
        self.fs_path = fs_path

    def load_fs_ann(self, name, target, fs_num, llm_name):
        """LLM-annotated training examples; the five annotation runs are merged by majority vote (>= 3 of 5)."""
        data = []
        for seed in range(5):
            path = os.path.join(SYNTHETIC_EXAMPLES, "01_llm_annotate_train", f"{target}_{name}_train_{llm_name}_{seed}_{fs_num}.json")
            with open(path, "r", encoding="utf-8") as file:
                data.append(json.load(file))

        lines = []
        for k in range(len(data[0])):
            labels = [run[k]["pred_label"] if len(run[k]["pred_label"]) > 0 else [] for run in data]
            merged_label = merge_aspect_lists(labels, minimum_appearance=3)
            lines.append(f"{data[0][k]['text']}####{merged_label}")
        return lines

    def load_aug_ann(self, name, target, fs_num, aug_method):
        """EDA-augmented examples, reordered so that the first n * fs_num lines hold n augmentations per example."""
        path = os.path.join(SYNTHETIC_EXAMPLES, f"02_{aug_method}_few_shot_augmenter", f"{target}_{name}_{fs_num}.txt")
        with open(path, "r", encoding="utf-8") as file:
            lines = [line.strip() for line in file]

        num_aug_for_example = int(len(lines) / fs_num)
        lines_sorted = []
        for j in range(num_aug_for_example):
            for i in range(fs_num):
                lines_sorted.append(lines[j + num_aug_for_example * i])

        return lines_sorted * 10

    def load_data(self, name, data_type, cv=False, seed=42, target="asqp", fs_num=0, fs_mode=False,
                  fs_ann_mode=False, llm_name="gemma3:27b", n_ann_examples="full", aug_mode=False, aug_method=None):
        """
        Load a dataset split ("train", "test", "dev" or "all") as a list of examples.

        fs_mode:     only the fs_num few-shot examples
        fs_ann_mode: few-shot examples + LLM-annotated examples (LA-ABSA)
        aug_mode:    few-shot examples + EDA-augmented examples
        Lines without any tuple are skipped.
        """
        if fs_mode or fs_ann_mode or aug_mode:
            dataset_paths = [os.path.join(self.fs_path, target, name, f"fs_{fs_num}", "examples.txt")]
        else:
            splits = ["train", "test", "dev"] if data_type == "all" else [data_type]
            dataset_paths = [os.path.join(self.base_path, target, name, f"{split}.txt") for split in splits]

        if fs_ann_mode:
            dataset_paths.append(os.path.join(SYNTHETIC_EXAMPLES, "01_llm_annotate_train"))
        if aug_mode:
            dataset_paths.append(os.path.join(SYNTHETIC_EXAMPLES, f"02_{aug_method}_few_shot_augmenter"))

        data = []
        for d_path in dataset_paths:
            if not os.path.exists(d_path):
                raise FileNotFoundError(f"Dataset file {d_path} not found.")

            if d_path.endswith("01_llm_annotate_train"):
                lines = self.load_fs_ann(name, target, fs_num, llm_name)
                if n_ann_examples != "full":
                    lines = lines[0:n_ann_examples - fs_num]
            elif d_path.endswith(f"02_{aug_method}_few_shot_augmenter"):
                lines = self.load_aug_ann(name, target, fs_num, aug_method)
                if n_ann_examples != "full":
                    lines = lines[0:fs_num * n_ann_examples]
            else:
                with open(d_path, "r", encoding="utf-8") as file:
                    lines = file.readlines()

            for idx, line in enumerate(lines):
                try:
                    text, aspects_str = line.split("####")
                    aspects = ast.literal_eval(aspects_str.strip())
                    aspect_list = []
                    for aspect in aspects:
                        aspect_dict = {"aspect_category": aspect[1], "polarity": aspect[2], "aspect_term": aspect[0]}
                        if target == "asqp":
                            aspect_dict["opinion_term"] = aspect[3]
                        aspect_list.append(aspect_dict)

                    if len(aspects) > 0:
                        data.append({
                            "id": f"{idx}_{name}_{d_path}",
                            "text": text.strip(),
                            "aspects": aspect_list,
                            "tuple_list": [tuple(aspect) for aspect in aspects],
                        })
                except ValueError as e:
                    print(f"Skipping line {idx} in {d_path} due to ValueError: {e}")

        if cv:
            return self.random_cross_validation_split(data, seed)
        return data

    def random_cross_validation_split(self, data, seed=42):
        """Five folds, stratified by aspect categories."""
        categories = [[el["aspect_category"] for el in an["aspects"]] for an in data]
        Y = MultiLabelBinarizer().fit_transform(categories)

        mskf = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        return [[data[i] for i in test_index] for _, test_index in mskf.split(np.zeros(len(Y)), Y)]
