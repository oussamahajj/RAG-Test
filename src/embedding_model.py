'''from sentence_transformers import SentenceTransformer

class EmbeddingModel:
    def __init__(self, model_name="sentence-transformers/paraphrase-MiniLM-L3-v2"):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts):
        return self.model.encode(texts)
'''

import requests

class EmbeddingModel:
    def __init__(self, api_token, model_name="mistralai/Mistral-Embed-Text-v0.1"):
        self.api_token = api_token
        self.model_name = model_name

    def encode(self, texts):
        url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{self.model_name}"
        headers = {"Authorization": f"Bearer {self.api_token}"}
        response = requests.post(url, headers=headers, json={"inputs": texts})
        return response.json()
