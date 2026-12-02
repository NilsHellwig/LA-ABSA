"""Scoring and table helpers shared by the analysis notebooks."""
from collections import Counter

import numpy as np


def compute_f1_scores_quad(pred_pt, gold_pt):
    """Micro precision, recall and F1 (in %) over exact tuple matches."""
    n_tp, n_fp, n_fn = 0, 0, 0
    n_gold, n_pred = 0, 0

    for i in range(len(pred_pt)):
        n_gold += len(gold_pt[i])
        n_pred += len(pred_pt[i])
        for t in pred_pt[i]:
            if t in gold_pt[i]:
                n_tp += 1
            else:
                n_fp += 1
        for t in gold_pt[i]:
            if t not in pred_pt[i]:
                n_fn += 1

    precision = float(n_tp) / float(n_pred) if n_pred != 0 else 0
    recall = float(n_tp) / float(n_gold) if n_gold != 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision != 0 or recall != 0 else 0

    return {
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100,
        "TP": n_tp,
        "FP": n_fp,
        "FN": n_fn,
    }


def unique_ac_in_gold_label(labels):
    return list({t[0] for label in labels for t in label})


def calc_f1_macro(labels, preds, unique_ac):
    """Mean of the per-aspect-category F1 scores (as a fraction)."""
    f1_scores = []
    for ac in unique_ac:
        pred_ac, label_ac = [], []
        for i in range(len(labels)):
            pred_tuples = preds[i] if i < len(preds) else []
            pred_ac.append([t for t in pred_tuples if len(t) > 0 and t[0] == ac])
            label_ac.append([t for t in labels[i] if len(t) > 0 and t[0] == ac])
        f1_scores.append(compute_f1_scores_quad(pred_ac, label_ac)["f1"] / 100.0)
    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


def score_predictions(loaded_json):
    """Scores for a result file with the keys `all_labels` and `all_preds`."""
    labels = loaded_json["all_labels"]
    preds = loaded_json["all_preds"]
    scores = compute_f1_scores_quad(preds, labels)
    scores["f1_macro"] = calc_f1_macro(labels, preds, unique_ac_in_gold_label(labels)) * 100
    return scores


def calc_mean(scores):
    return {key: np.mean([s[key] for s in scores]) for key in scores[0]}


def merge_aspect_lists(aspect_lists, minimum_appearance=3):
    """Majority vote: keep a tuple as often as it occurs in at least `minimum_appearance` lists."""
    counters = [dict(Counter(["#####".join(aspect) for aspect in aspect_list])) for aspect_list in aspect_lists]
    unique_tuples = list({key for counter in counters for key in counter})

    label = []
    for tuple_str in unique_tuples:
        counts = sorted([counter.get(tuple_str, 0) for counter in counters], reverse=True)
        label += counts[minimum_appearance - 1] * [tuple(tuple_str.split("#####"))]
    return label


def round_numbers(df, columns, n_rest=2):
    """Format numeric cells with `n_rest` decimals; strings are kept as they are."""
    df_copy = df.copy()

    def round_cell(val):
        if isinstance(val, str) and val.startswith(r"\textbf{"):
            return rf"\textbf{{{float(val[len(r'\textbf{'):-1]):.{n_rest}f}}}"
        if isinstance(val, str):
            return val
        try:
            return f"{float(val):.{n_rest}f}"
        except Exception:
            return val

    for col in [c for c in df.columns if c in columns]:
        df_copy[col] = df_copy[col].apply(round_cell)
    return df_copy


def fill_template(template, values, placeholder="xxxx"):
    """Replace the placeholders in `template` one by one with `values`."""
    for value in values:
        template = template.replace(placeholder, str(value), 1)
    return template
