import time

import ollama


class LLM:
    """LLM served by a local Ollama instance."""

    def __init__(self, base_model="gemma3:27b"):
        self.model_name = base_model

    def predict(self, prompt, seed=0, stop=["]"], temperature=0.8, num_ctx=4096):
        """Returns the completion (with the stop token "]" appended again) and the duration in seconds."""
        prediction_start_time = time.time()
        response = ollama.generate(
            model=self.model_name,
            options=dict(seed=seed, temperature=temperature, num_ctx=num_ctx, stop=stop),
            prompt=prompt,
        )
        return response["response"] + "]", time.time() - prediction_start_time
