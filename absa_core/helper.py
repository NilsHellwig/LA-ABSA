import os
import shutil
from collections import Counter

from send2trash import send2trash


class DotDict(dict):
    def __getattr__(self, attr):
        try:
            return self[attr]
        except KeyError:
            raise AttributeError(f"'DotDict' object has no attribute '{attr}'")

    def __setattr__(self, attr, value):
        self[attr] = value

    def __delattr__(self, attr):
        try:
            del self[attr]
        except KeyError:
            raise AttributeError(f"'DotDict' object has no attribute '{attr}'")


def clean_up(output_directory="./classifier/outputs"):
    """Remove the training output directory and a leftover example.txt."""
    if os.path.exists(output_directory):
        shutil.rmtree(output_directory)
        print(f"Directory {output_directory} has been deleted.")
    else:
        print(f"Directory {output_directory} does not exist.")

    example_file_path = "example.txt"
    if os.path.exists(example_file_path):
        send2trash(example_file_path)
        print(f"File {example_file_path} has been moved to trash.")
    else:
        print(f"File {example_file_path} does not exist; nothing to move to trash.")


def create_output_directory(output_directory="./classifier/outputs"):
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
        print(f"Directory {output_directory} has been created.")
    else:
        print(f"Directory {output_directory} already exists.")


def merge_aspect_lists(aspect_lists, minimum_appearance=3):
    """Majority vote over several predictions: a tuple is kept as often as it occurs in at least `minimum_appearance` lists."""
    counters = [dict(Counter(["#####".join(aspect) for aspect in aspect_list])) for aspect_list in aspect_lists]
    unique_tuples = list({key for counter in counters for key in counter})

    label = []
    for tuple_str in unique_tuples:
        counts = sorted([counter.get(tuple_str, 0) for counter in counters], reverse=True)
        label += counts[minimum_appearance - 1] * [tuple(tuple_str.split("#####"))]
    return label
