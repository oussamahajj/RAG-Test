from transformers import pipeline

class LLMModel:
    def __init__(self, model_name="google/flan-t5-small"):
        self.model = pipeline("text2text-generation", model=model_name)

    def generate(self, prompt):
        return self.model(prompt, max_length=200)[0]["generated_text"]
