from vllm import LLM
import torch, json, argparse
from vllm import SamplingParams
from vllm.lora.request import LoRARequest
import json, sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from validator import to_pred_list
import threading, subprocess, time, numpy as np

# The evaluation data and the LoRA adapter are written to the working directory by classifier.py.
base_dir = os.getcwd()

parser = argparse.ArgumentParser(description="Run LLM model")
parser.add_argument(
    "--model-name-or-path",
    "-m",
    type=str,
    default="Meta-Llama-3.1-8B-bnb-4bit",
    help="Model name or path",
)
parser.add_argument("--seed", "-s", type=int, default=0, help="Random seed")
parser.add_argument("--evaluation_data", "-e", type=str, help="Path to evaluation data")

parser.add_argument(
    "--temperature",
    "-t",
    type=float,
    default=0,
    help="Temperature for sampling",
)

parser.add_argument(
    "--max-model-len",
    "-ml",
    type=int,
    default=4096,
    help="Maximum model length",
)

parser.add_argument(
    "--max-new-tokens",
    "-mnt",
    type=int,
    default=1024,
    help="Maximum new tokens to generate",
)

parser.add_argument(
    "--task",
    "-ta",
    type=str,
    default="asqp",
    help="Task to run",
)

parser.add_argument(
    "--model_path",
    "-mp",
    type=str,
    help="Path to the model",
)

args = parser.parse_args()

model_name_or_path = args.model_name_or_path
seed = args.seed
evaluation_data_path = args.evaluation_data
temperature = args.temperature
max_model_len = args.max_model_len
max_new_tokens = args.max_new_tokens
task = args.task
model_path = args.model_path


# load the evaluation data (json)
with open(f"{base_dir}/{evaluation_data_path}", "r", encoding="utf-8") as f:
    eval_data = json.load(f)

all_prompts = eval_data["all_prompts"]
all_labels = eval_data["all_labels"]

# Load the model
model = LLM(
    model="unsloth/" + model_name_or_path,
    tokenizer="unsloth/" + model_name_or_path,
    dtype="bfloat16",
    max_model_len=max_model_len,
    tensor_parallel_size=torch.cuda.device_count(),
    seed=seed,
    enable_lora=True,
    max_lora_rank=64,
    max_num_seqs=20,
    gpu_memory_utilization=0.6,
    quantization="bitsandbytes", load_format="bitsandbytes"
)

# Generate predictions
config = {
    "temperature": temperature,
    "max_new_tokens": max_new_tokens,
    "top_k": -1,
    "top_p": 1,
}


def createSamplingParams(config):
    STOP_WORDS = ["### Input:", "\n\n", "Sentence:"]

    return SamplingParams(
        temperature=config["temperature"],
        stop=STOP_WORDS,
        max_tokens=config["max_new_tokens"],
        top_k=config["top_k"],
        top_p=config["top_p"],
        skip_special_tokens=True,
    )


sampling_params = createSamplingParams(config)

def monitor_gpu(stop_evt, mem_list, power_list, interval=0.5):
    cmd = [
        "nvidia-smi",
        "--query-gpu=memory.used,power.draw",
        "--format=csv,noheader,nounits"
    ]
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(cmd).decode().strip().split(',')
            mem_list.append(float(out[0]))
            power_list.append(float(out[1]))
        except Exception:
            pass
        time.sleep(interval)

# GENERATION with monitoring
mem_usage_gen, power_usage_gen = [], []
stop_evt_gen = threading.Event()
gen_mon = threading.Thread(
    target=monitor_gpu,
    args=(stop_evt_gen, mem_usage_gen, power_usage_gen),
    daemon=True
)
gen_mon.start()

time_gen_start = time.time()
model_outputs = model.generate(
    all_prompts,
    sampling_params,
    lora_request=LoRARequest("adapter", 1, base_dir+"/"+model_path)
)
time_gen_end = time.time()

stop_evt_gen.set()
gen_mon.join()

# compute generation averages
results = {}
results['gen_time_s'] = time_gen_end - time_gen_start
results['avg_gpu_vram_eval_MB'] = float(np.mean(mem_usage_gen)) if mem_usage_gen else None
results['avg_gpu_power_eval_W'] = float(np.mean(power_usage_gen)) if power_usage_gen else None


all_preds = []

def extract_output_as_list(output_raw, task):
    try:
        output_label = output_raw

        n_elements = {"asqp": 4, "tasd": 3, "e2e": 2}
        output_label = to_pred_list(output_label, n_elements[task])
        output_label = [
            list(_tuple) for _tuple in output_label if len(_tuple) == n_elements[task]
        ]
        # switch first and second element of each tuple
        output_label = [[_tuple[1], _tuple[0], *_tuple[2:]] for _tuple in output_label]
    except:
        output_label = []
    return output_label
 
for k in range(len(model_outputs)):
   all_preds.append(extract_output_as_list(model_outputs[k].outputs[0].text, task))

for k in range(len(all_labels)):
   all_labels[k] = [
       list(_tuple) for _tuple in all_labels[k]
   ] 
   
   
def compute_f1_scores(pred_pt, gold_pt):
    n_tp, n_gold, n_pred = 0, 0, 0

    for i in range(len(pred_pt)):
        n_gold += len(gold_pt[i])
        n_pred += len(pred_pt[i])

        for t in pred_pt[i]:
            if t in gold_pt[i]:
                n_tp += 1
                
    precision = float(n_tp) / float(n_pred) if n_pred != 0 else 0
    recall = float(n_tp) / float(n_gold) if n_gold != 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision != 0 or recall != 0
        else 0
    )
    scores = {"precision": precision, "recall": recall, "f1": f1}

    return scores

scores = compute_f1_scores(all_preds, all_labels)

print("#######")
print(json.dumps({"scores": scores, "all_preds": all_preds, "gen_time_s": results['gen_time_s'], "avg_gpu_vram_eval_MB": results['avg_gpu_vram_eval_MB'], "avg_gpu_power_eval_W": results['avg_gpu_power_eval_W']}))