"""
Easy Data Augmentation (EDA) of the 10 / 50 few-shot examples (baseline).

Each augmentation applies random insertion (synonym of a random token), random deletion,
random swap and synonym replacement. An augmentation is kept if all aspect / opinion terms
still occur in the sentence; after 11 failed attempts the original example is stored instead.
2000 / n_few_shot augmentations are generated per example; the trainer uses the first 2, 5, 10 or 15.

Output: _out_synthetic_examples/02_eda_few_shot_augmenter/{task}_{dataset}_{n_few_shot}.txt
Run from the repository root: python 01_create_annotated_examples/02_eda_few_shot_augmenter.py
"""
import itertools
import os
import random
import re
import sys

import nltk
import spacy
from nltk.corpus import wordnet as wn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO_ROOT, "absa_core"))

from validator import validate_label

FS_EXAMPLES = os.path.join(REPO_ROOT, "absa_core", "fs_examples")
OUTPUT_DIR = os.path.join(REPO_ROOT, "_out_synthetic_examples", "02_eda_few_shot_augmenter")
N_AUGMENTATIONS_TOTAL = 2000
MAX_FAILED_ATTEMPTS = 10

nlp = spacy.load("en_core_web_md")
nltk.download("wordnet")

synonym_cache = {}


def get_synonym(word):
    """
    WordNet synonym of `word` (single words only); the word itself if there is none.
    First call: the synonym most similar to the word (spaCy vectors). Later calls: a random synonym from the cache.
    """
    if word in synonym_cache:
        if len(synonym_cache[word]) < 1:
            return word
        return random.choice(synonym_cache[word])

    candidates = {
        lemma.name().replace("_", " ")
        for synset in wn.synsets(word)
        for lemma in synset.lemmas()
        if lemma.name().replace("_", " ").lower() != word.lower()
    }
    candidates = [cand for cand in candidates if " " not in cand]
    synonym_cache[word] = candidates
    if len(candidates) < 1:
        return word

    doc = nlp(word)
    best_synonym, best_score = None, -1
    for cand in candidates:
        sim = doc.similarity(nlp(cand))
        if sim > best_score:
            best_score, best_synonym = sim, cand
    return best_synonym


def augment(sentence_tokens, tuples):
    """One EDA augmentation: insertion, deletion, swap, synonym replacement (also applied to the terms)."""
    tuples_aug = [list(t) for t in tuples.copy()]
    tokens = sentence_tokens.copy()

    # 1. Random insertion of a synonym of a random token
    random_word = random.choice(tokens)
    tokens.insert(random.randint(0, len(tokens)), get_synonym(random_word))

    # 2. Random deletion
    tokens.remove(random.choice(tokens))

    # 3. Random swap
    index1 = tokens.index(random.choice(tokens))
    index2 = tokens.index(random.choice(tokens))
    tokens[index1], tokens[index2] = tokens[index2], tokens[index1]

    # 4. Synonym replacement; terms starting with the replaced token are updated as well
    random_word = random.choice(tokens)
    synonym = get_synonym(random_word)
    tokens = [synonym if token == random_word else token for token in tokens]

    pattern = r"^\b{}\b".format(re.escape(random_word))
    for t in tuples_aug:
        if re.match(pattern, t[0]):
            t[0] = re.sub(pattern, synonym, t[0], count=1)
        if len(t) > 3 and re.match(pattern, t[3]):
            t[3] = re.sub(pattern, synonym, t[3], count=1)

    return " ".join(tokens), [tuple(t) for t in tuples_aug]


def augment_examples(file_path_save, task, dataset_name, n_few_shot):
    with open(os.path.join(FS_EXAMPLES, task, dataset_name, f"fs_{n_few_shot}", "examples.txt"), "r") as f:
        lines = f.readlines()

    lines_save = []
    for idx, line in enumerate(lines):
        sentence_original = line.split("####")[0]
        tuples = eval(line.split("####")[1])
        sentence_tokens = sentence_original.split(" ")

        for k in range(int(N_AUGMENTATIONS_TOTAL / len(lines))):
            if k % 10 == 0:
                print(idx, ":", k)

            n_failed = 0
            while True:
                aug_sentence, tuples_aug = augment(sentence_tokens, tuples)
                validation = validate_label(tuples_aug, aug_sentence, is_string=False, check_unique_ac=False,
                                            unique_aspect_categories=[], task=task)
                if len(validation) == 1:
                    lines_save.append(aug_sentence + "####" + str(tuples_aug))
                    print(tuples_aug)
                    break
                n_failed += 1
                if n_failed > MAX_FAILED_ATTEMPTS:
                    lines_save.append(sentence_original + "####" + str(tuples))
                    break

    with open(file_path_save, "w") as f:
        f.write("\n".join(lines_save))


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for fs, dataset_name, task in itertools.product([10, 50], ["coursera", "rest16", "hotels", "flightabsa", "rest15"], ["asqp", "tasd"]):
        augment_examples(
            file_path_save=os.path.join(OUTPUT_DIR, f"{task}_{dataset_name}_{fs}.txt"),
            task=task,
            dataset_name=dataset_name,
            n_few_shot=fs,
        )
