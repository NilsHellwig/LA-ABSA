"""
LLM annotation with time and GPU measurements (energy / time analysis, plots/02_efficiency.ipynb).

Annotates a 5% sample of each training split and stores time, mean GPU power and VRAM per example.
Output: _out_synthetic_examples/01_llm_annotate_train/{task}_{dataset}_train_{model}_{seed}_{n_few_shot}_PERFORMANCE.json
Run from the repository root: python 01_create_annotated_examples/01_llm_annotate_train_with_time.py
"""
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "llm_annotate_train", os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_llm_annotate_train.py")
)
llm_annotate_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(llm_annotate_train)

if __name__ == "__main__":
    llm_annotate_train.main(measure_performance=True)
