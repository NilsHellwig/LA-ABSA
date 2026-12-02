"""
LLM annotation (LA-ABSA annotator module).

Gemma-3-27B (Ollama) annotates the training split of each dataset with 0, 10 or 50 few-shot
examples, once per seed. Invalid outputs are regenerated (new seed) up to 10 times; after
that the label is set to []. The five runs are merged by majority vote when the data is
loaded for training (absa_core/dataloader.py).

Output: _out_synthetic_examples/01_llm_annotate_train/{task}_{dataset}_train_{model}_{seed}_{n_few_shot}.json
Run from the repository root: python 01_create_annotated_examples/01_llm_annotate_train.py
"""
import concurrent.futures
import itertools
import json
import os
import random
import subprocess
import sys
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO_ROOT, "absa_core"))

from dataloader import DataLoader
from llm import LLM
from promptloader import PromptLoader
from validator import validate_label

ABSA_CORE = os.path.join(REPO_ROOT, "absa_core")
OUTPUT_DIR = os.path.join(REPO_ROOT, "_out_synthetic_examples", "01_llm_annotate_train")
SPLIT_SEED = 42
MAX_INVALID_PREDICTIONS = 10
# Decoding temperature of the first generation per example and of all regenerations.
FIRST_ATTEMPT_TEMPERATURE = 0
TEMPERATURE = 0.8
# Seconds before a generation is aborted and retried; None waits without a limit.
TIMEOUT = None

dataloader = DataLoader()
promptloader = PromptLoader()


class GpuMonitor:
    """Samples GPU memory (MiB) and power draw (W) via nvidia-smi in a background thread."""

    def __init__(self, interval=0.1):
        self.interval = interval
        self.vram_values, self.watt_values = [], []
        self._running = False

    def _run(self):
        while self._running:
            try:
                result = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,power.draw", "--format=csv,noheader,nounits"],
                    encoding="utf-8",
                )
                for line in result.strip().split("\n"):
                    mem_str, watt_str = line.split(",")
                    self.vram_values.append(float(mem_str.strip()))
                    self.watt_values.append(float(watt_str.strip()))
            except Exception as e:
                print(f"Could not read nvidia-smi: {e}")
            time.sleep(self.interval)

    def __enter__(self):
        self.vram_values, self.watt_values = [], []
        self._running = True
        self.start_time = time.time()
        self._thread = threading.Thread(target=self._run)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._running = False
        self._thread.join()
        self.duration = time.time() - self.start_time

    @property
    def mean_vram(self):
        return sum(self.vram_values) / len(self.vram_values) if self.vram_values else 0

    @property
    def mean_watt(self):
        return sum(self.watt_values) / len(self.watt_values) if self.watt_values else 0


def run_with_timeout(llm, prompt, seed, temp, timeout=TIMEOUT):
    if timeout is None:
        return llm.predict(prompt, seed, stop=["]"], temperature=temp)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future = executor.submit(llm.predict, prompt, seed, stop=["]"], temperature=temp)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"Prediction took longer than {timeout} seconds.")


def output_path(task, dataset_name, dataset_type, llm_base_model, seed, n_few_shot, measure_performance):
    suffix = "_PERFORMANCE" if measure_performance else ""
    return os.path.join(OUTPUT_DIR, f"{task}_{dataset_name}_{dataset_type}_{llm_base_model}_{seed}_{n_few_shot}{suffix}.json")


def annotate_example(llm, prompt, example, unique_aspect_categories, task, seed):
    """Annotate one example; regenerate with a new seed (+5) while the output is invalid."""
    prediction = {"invalid_precitions_label": [], "init_seed": seed}
    while True:
        while True:
            try:
                print("Start")
                temperature = FIRST_ATTEMPT_TEMPERATURE if not prediction["invalid_precitions_label"] else TEMPERATURE
                output, duration = run_with_timeout(llm, prompt, seed, temp=temperature)
                break
            except Exception:
                print("Exception")

        output_raw = output
        output = output.replace("\n", "")
        validator_output = validate_label(output, example["text"], unique_aspect_categories, task=task, allow_small_variations=True)

        if validator_output[0] is not False:
            prediction.update(pred_raw=output_raw, pred_label=validator_output[0], duration_label=duration, seed=seed)
            return prediction

        prediction["invalid_precitions_label"].append({
            "pred_label_raw": output_raw,
            "pred_label": validator_output[0],
            "duration_label": duration,
            "seed": seed,
            "regeneration_reason": validator_output[1],
        })
        seed += 5
        if len(prediction["invalid_precitions_label"]) >= MAX_INVALID_PREDICTIONS:
            prediction.update(pred_label=[], duration_label=duration, seed=seed)
            return prediction


def create_annotations(task, dataset_name, dataset_type, llm_base_model, seed, n_few_shot, measure_performance=False):
    """
    Annotate the training split, except the n_few_shot examples used in the prompt.

    measure_performance: annotate a 5% sample and record time, GPU power and VRAM per example
    (used for the energy and time analysis).
    """
    print(f"TASK: {task}, DATASET: {dataset_name}, DATASET_TYPE: {dataset_type}, LLM: {llm_base_model}, "
          f"SEED: {seed}, N_FEW_SHOT: {n_few_shot}")

    llm = LLM(llm_base_model)
    unique_aspect_categories = sorted({
        aspect["aspect_category"]
        for entry in dataloader.load_data(name=dataset_name, data_type="all", target=task)
        for aspect in entry["aspects"]
    })

    # Few-shot examples: the first n_few_shot examples of the stratified folds; the rest is annotated.
    dataset_train = dataloader.load_data(name=dataset_name, data_type="train", target=task)
    folds = dataloader.random_cross_validation_split(dataset_train, seed=SPLIT_SEED)
    examples = folds[0] + folds[1] + folds[2] + folds[3] + folds[4]
    random.seed(SPLIT_SEED)
    dataset_annotation = examples[n_few_shot:]
    few_shot_examples = examples[0:n_few_shot] if n_few_shot > 0 else []
    if n_few_shot > 0:
        print(len(few_shot_examples), len(dataset_annotation), len(dataset_train))

    # Store the few-shot examples; they are part of the training data of the fine-tuned models.
    fs_examples_ids = [int(example["id"].split("_")[0]) for example in few_shot_examples]
    with open(os.path.join(ABSA_CORE, "datasets", task, dataset_name, "train.txt"), "r") as f:
        lines = f.readlines()
    output_dir_fs = os.path.join(ABSA_CORE, "fs_examples", task, dataset_name, f"fs_{n_few_shot}")
    os.makedirs(output_dir_fs, exist_ok=True)
    with open(os.path.join(output_dir_fs, "examples.txt"), "w") as f:
        f.write("".join(lines[i] for i in fs_examples_ids if 0 <= i < len(lines)))

    if measure_performance:
        dataset_annotation = random.sample(dataset_annotation, int(len(dataset_annotation) * 0.05))

    predictions = []
    for idx, example in enumerate(dataset_annotation):
        prompt = promptloader.load_prompt(task=task, aspects=unique_aspect_categories, examples=few_shot_examples,
                                          seed_examples=seed, input_example=example, shuffle_examples=True)

        if measure_performance:
            with GpuMonitor() as monitor:
                prediction = annotate_example(llm, prompt, example, unique_aspect_categories, task, seed)
            prediction.update(avg_gpu_power_eval_W=monitor.mean_watt, avg_gpu_vram_eval_MB=monitor.mean_vram,
                              total_time_eval=monitor.duration)
        else:
            prediction = annotate_example(llm, prompt, example, unique_aspect_categories, task, seed)

        prediction = {"task": task, "dataset_name": dataset_name, "dataset_type": dataset_type,
                      "llm_base_model": llm_base_model, "id": example["id"], **prediction}
        print(f"####### {idx}/{len(dataset_annotation)} ### ", idx, "\nText:", example["text"],
              "\nLabel:", prediction["pred_label"], "\nRegenerations:", prediction["invalid_precitions_label"])
        predictions.append(dict(prediction, **example))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = output_path(task, dataset_name, dataset_type, llm_base_model, seed, n_few_shot, measure_performance)
    with open(path, "w", encoding="utf-8") as json_file:
        json.dump(predictions, json_file, ensure_ascii=False, indent=4)


def main(measure_performance=False):
    seeds = [0, 1, 2, 3, 4]
    n_few_shot = [50, 10, 0]
    datasets = ["rest15", "rest16", "hotels", "flightabsa", "coursera"]
    tasks = ["asqp", "tasd"]
    models = ["gemma3:27b"]

    for seed, fs, dataset_name, task, model in itertools.product(seeds, n_few_shot, datasets, tasks, models):
        path = output_path(task, dataset_name, "train", model, seed, fs, measure_performance)
        if os.path.exists(path):
            print(f"Skipping: {path} already exists.")
            continue
        create_annotations(task, dataset_name, "train", model, seed, fs, measure_performance)


if __name__ == "__main__":
    main()
