"""
LA-ABSA fine-tuning with time and GPU measurements (energy / time analysis, plots/02_efficiency.ipynb).

Trains a single epoch per condition (LLaMA: on half of the training data); the notebook scales the
training cost to the full number of epochs.
Output: _out_fine_tunings/01_llm_annotate_train/{method}_full_{task}_{n_few_shot}_{dataset}_{seed}_PERFORMANCE.json
Run from the repository root: python 02_trainer/01_train_llm_annotations_with_time.py
"""
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "train_llm_annotations", os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_train_llm_annotations.py")
)
train_llm_annotations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_llm_annotations)

if __name__ == "__main__":
    train_llm_annotations.main(measure_performance=True)
