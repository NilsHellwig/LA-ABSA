# LA-ABSA: LLM-as-an-Annotator for Aspect-Based Sentiment Analysis

<div align="center">

**LLM-as-an-Annotator: Training Lightweight Models with LLM-Annotated Examples for Aspect Sentiment Tuple Prediction**

Accepted at **LREC 2026** (15th edition) · Palma, Mallorca (Spain)

[![Paper](https://img.shields.io/badge/Paper_Download-LREC%202026-blue?style=for-the-badge&logo=googlescholar)](https://aclanthology.org/2026.lrec-1.632/)
[![Correspondence](https://img.shields.io/badge/Contact-Nils%20Hellwig-darkred?style=for-the-badge&logo=minutemailer)](mailto:nils-constantin.hellwig@ur.de)

---

**Nils Constantin Hellwig¹* · Jakob Fehle¹ · Udo Kruschwitz² · Christian Wolff¹**

¹Media Informatics Group, University of Regensburg, Germany  
²Information Science Group, University of Regensburg, Germany

*✉ Correspondence to: [nils-constantin.hellwig@ur.de](mailto:nils-constantin.hellwig@ur.de)*  
`{nils-constantin.hellwig, jakob.fehle, udo.kruschwitz, christian.wolff}@ur.de`

---

</div>

> **Abstract:** Training models for Aspect-Based Sentiment Analysis (ABSA) tasks requires manually annotated data, which is expensive and time-consuming to obtain. This paper introduces LA-ABSA, a novel approach that leverages Large Language Model (LLM)-generated annotations to fine-tune lightweight models for complex ABSA tasks. We evaluate our approach on five datasets for Target Aspect Sentiment Detection (TASD) and Aspect Sentiment Quad Prediction (ASQP). Our approach outperformed previously reported augmentation strategies and achieved competitive performance with LLM-prompting in low-resource scenarios, while providing substantial energy efficiency benefits. For example, using 50 annotated examples for in-context learning (ICL) to guide the annotation of unlabeled data, LA-ABSA achieved an F1 score of 49.85 for ASQP on the SemEval Rest16 dataset, closely matching the performance of ICL prompting with Gemma-3-27B (51.10), while requiring significantly lower computational resources.

---

## 🚀 Overview

This repository contains the official implementation of **LA-ABSA**: an LLM (Gemma-3-27B) annotates unlabelled training examples, guided by 0, 10 or 50 human-annotated examples, and lightweight T5-based models (DLO, Paraphrase) are fine-tuned on the result. Tasks: Target Aspect Sentiment Detection (TASD) and Aspect Sentiment Quad Prediction (ASQP).

## 📁 Repository Structure

| Path | Content |
|---|---|
| `absa_core/` | Data loader, prompt loader, output validator, Ollama client, trainers and the DLO / Paraphrase classifiers; prompts. Datasets and few-shot examples go to `absa_core/datasets/` and `absa_core/fs_examples/` (not included, see Datasets) |
| `01_create_annotated_examples/` | `01_llm_annotate_train.py`: LLM annotation (5 seeds per setting); `02_eda_few_shot_augmenter.py`: EDA baseline |
| `02_trainer/` | `01_train_llm_annotations.py`: fine-tuning on the LLM-annotated examples; `03_train_traditional_augmentation.py`: EDA baseline |
| `_out_synthetic_examples/` | LLM annotations and EDA augmentations used in the paper |
| `plots/` | Notebooks that create the tables, figures and numbers of the paper |

The `*_with_time.py` scripts run the same pipeline on a sample and record time, GPU power and memory for the energy analysis.

## 📦 Datasets

The datasets (Rest15, Rest16, FlightABSA, OATS Coursera, OATS Hotels) and the few-shot examples are not included in this repository. They are available on request. Place them in `absa_core/datasets/` and `absa_core/fs_examples/`. These paths are listed in `.gitignore`.

## 🛠️ Setup & Usage

All scripts are run from the repository root.

1. **Annotation and analysis environment**

   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_md   # EDA baseline only
   ollama pull gemma3:27b
   ```

2. **Fine-tuning environment** (DLO and Paraphrase need an older stack, Python 3.7):

   ```bash
   conda create -n t5 python=3.7.13 && conda activate t5
   pip install torch==1.13.1+cu116 -f https://download.pytorch.org/whl/torch_stable.html
   pip install -r absa_core/classifier/requirements_t5.txt
   ```

3. **Annotate** the training splits with Gemma-3-27B (writes `_out_synthetic_examples/01_llm_annotate_train/`):

   ```bash
   python 01_create_annotated_examples/01_llm_annotate_train.py
   ```

4. **Fine-tune** DLO and Paraphrase on the annotations (writes `_out_fine_tunings/01_llm_annotate_train/`):

   ```bash
   python 02_trainer/01_train_llm_annotations.py
   ```

5. **EDA baseline** (optional):

   ```bash
   python 01_create_annotated_examples/02_eda_few_shot_augmenter.py
   python 02_trainer/03_train_traditional_augmentation.py
   ```

6. **Evaluate**: the notebooks in `plots/` (run in order, working directory `plots/`) compute the scores from the prediction files and write the LaTeX tables.

All scripts skip settings whose output file already exists.

For a general-purpose toolkit for LLM-based ABSA (prompting, fine-tuning, evaluation), see [absa-toolkit](https://github.com/NilsHellwig/absa-toolkit).

## 📜 Citation

```bibtex
@inproceedings{hellwig-etal-2026-llm,
    title = "{LLM}-as-an-Annotator: Training Lightweight Models with {LLM}-Annotated Examples for Aspect Sentiment Tuple Prediction",
    author = "Hellwig, Nils Constantin  and
      Fehle, Jakob  and
      Kruschwitz, Udo  and
      Wolff, Christian",
    editor = "Piperidis, Stelios  and
      Bel, N{\'u}ria  and
      van den Heuvel, Henk  and
      Ide, Nancy  and
      Krek, Simon  and
      Toral, Antonio",
    booktitle = "Proceedings of the Fifteenth Language Resources and Evaluation Conference",
    month = may,
    year = "2026",
    address = "Palma de Mallorca, Spain",
    publisher = "ELRA Language Resource Association",
    url = "https://aclanthology.org/2026.lrec-1.632/",
    doi = "10.63317/43srcdyc52cd",
    pages = "7955--7972",
    abstract = "Training models for Aspect-Based Sentiment Analysis (ABSA) tasks requires manually annotated data, which is expensive and time-consuming to obtain. This paper introduces LA-ABSA, a novel approach that leverages Large Language Model (LLM)-generated annotations to fine-tune lightweight models for complex ABSA tasks. We evaluate our approach on five datasets for Target Aspect Sentiment Detection (TASD) and Aspect Sentiment Quad Prediction (ASQP). Our approach outperformed previously reported augmentation strategies and achieved competitive performance with LLM-prompting in low-resource scenarios, while providing substantial energy efficiency benefits. For example, using 50 annotated examples for in-context learning (ICL) to guide the annotation of unlabeled data, LA-ABSA achieved an F1 score of 49.85 for ASQP on the SemEval Rest16 dataset, closely matching the performance of ICL prompting with Gemma-3-27B (51.10), while requiring significantly lower computational resources."
}
```
