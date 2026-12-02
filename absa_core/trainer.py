"""Fine-tuning entry points: Paraphrase, DLO (T5-base) and LoRA fine-tuning of an LLM."""
import os
import shutil

from dataloader import DataLoader
from helper import DotDict


def _run(train_function, default_args, kwargs):
    """Override the defaults with `kwargs`, load missing train/test sets, train, and clear the output directory."""
    for key, value in kwargs.items():
        if key not in default_args:
            raise ValueError(f"Unknown argument: {key}")
        default_args[key] = value

    dataloader = DataLoader()
    if default_args["train_ds"] is None:
        default_args["train_ds"] = dataloader.load_data(name=default_args["dataset"], data_type="train", target=default_args["task"])
    if default_args["test_ds"] is None:
        default_args["test_ds"] = dataloader.load_data(name=default_args["dataset"], data_type="test", target=default_args["task"])

    print("Train Dataset length:", len(default_args["train_ds"]))
    print("Test Dataset length:", len(default_args["test_ds"]))

    scores = train_function(default_args)

    shutil.rmtree(default_args["output_dir"])
    os.makedirs(default_args["output_dir"], exist_ok=True)
    return scores


def train_paraphrase(**kwargs):
    from classifier.paraphrase.classifier import train_function_paraphrase

    default_args = DotDict({
        "task": "asqp",
        "dataset": "rest15",
        "model_name_or_path": "t5-base",
        "do_train": True,
        "do_eval": False,
        "do_direct_eval": True,
        "do_inference": False,
        "max_seq_length": 128,
        "n_gpu": 0,
        "train_batch_size": 16,
        "eval_batch_size": 16,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-4,
        "num_train_epochs": 20,
        "seed": 42,
        "weight_decay": 0.0,
        "adam_epsilon": 1e-8,
        "warmup_steps": 0.0,
        "output_dir": "classifier/outputs",
        "train_ds": None,
        "test_ds": None,
    })
    return _run(train_function_paraphrase, default_args, kwargs)


def train_dlo(**kwargs):
    from classifier.dlo.classifier import train_function_dlo

    default_args = DotDict({
        "task": "asqp",
        "dataset": "rest15",
        "model_name_or_path": "t5-base",
        "do_train": True,
        "do_eval": False,
        "do_direct_eval": True,
        "do_inference": False,
        "max_seq_length": 200,
        "n_gpu": 0,
        "train_batch_size": 16,
        "eval_batch_size": 16,
        "gradient_accumulation_steps": 1,
        "learning_rate": 2e-4,
        "num_train_epochs": 20,
        "seed": 42,
        "weight_decay": 0.0,
        "adam_epsilon": 1e-8,
        "warmup_steps": 0.0,
        "output_dir": "classifier/outputs",
        "train_ds": None,
        "test_ds": None,
        "top_k": 5,
    })
    return _run(train_function_dlo, default_args, kwargs)


def train_llm(**kwargs):
    from classifier.llm.classifier import train_function_llm

    default_args = DotDict({
        "task": "asqp",
        "dataset": "rest15",
        "model_name_or_path": "gemma-3-4b-it",
        "train_batch_size": 16,
        "eval_batch_size": 16,
        "learning_rate": 2e-4,
        "num_train_epochs": 10,
        "seed": 42,
        "train_ds": None,
        "test_ds": None,
        "unique_aspect_categories": None,
        "language": "en",
        "max_seq_length": 1024,
        "max_new_tokens": 256,
        "max_num_regenerations_eval": 10,
        "temperature": 0,
        "output_dir": "classifier/outputs",
        "cond_name": None,
        "max_model_len": 4096,
    })
    return _run(train_function_llm, default_args, kwargs)
