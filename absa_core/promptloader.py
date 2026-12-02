import os
import random

ABSA_CORE = os.path.dirname(os.path.abspath(__file__))


class PromptLoader:
    def __init__(self, base_path=os.path.join(ABSA_CORE, "prompt")):
        self.base_path = base_path

    def load_prompt(self, task="asqp", aspects=[], examples=[], seed_examples=42, input_example=None, shuffle_examples=True):
        """Annotation prompt: task description with the aspect categories, the few-shot examples and the text to annotate."""
        random.seed(seed_examples)
        if shuffle_examples:
            random.shuffle(examples)

        prompt_path = os.path.join(self.base_path, task, "prompt.txt")
        if not os.path.exists(prompt_path):
            raise FileNotFoundError(f"Prompt file {prompt_path} not found.")
        with open(prompt_path, "r", encoding="utf-8") as file:
            prompt = file.read()

        prompt = prompt.replace("[[aspect_category]]", str(aspects)[1:-1])

        example_str = ""
        for example in examples:
            example_str += f'Text: {example["text"]}\nSentiment Elements: {str(example["tuple_list"])}\n'
        prompt = prompt.replace("[[examples]]", example_str)

        return prompt + "Text: " + input_example["text"] + "\nSentiment Elements:"
