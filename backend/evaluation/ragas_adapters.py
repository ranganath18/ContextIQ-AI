
import asyncio

import instructor
from groq import AsyncGroq, Groq
from sentence_transformers import SentenceTransformer

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM


class GroqRagasLLM(InstructorBaseRagasLLM):
    """Connect Ragas structured generation to the existing Groq model."""

    def __init__(self, api_key: str, model: str):
        self.model = model

        self.client = instructor.from_groq(
            Groq(api_key=api_key),
            model=model,
            mode=instructor.Mode.MD_JSON,
        )

        self.async_client = instructor.from_groq(
            AsyncGroq(api_key=api_key),
            model=model,
            mode=instructor.Mode.MD_JSON,
        )

    def generate(self, prompt: str, response_model):
        return self.client.create(
            messages=[{"role": "user", "content": prompt}],
            response_model=response_model,
        )

    async def agenerate(self, prompt: str, response_model):
        return await self.async_client.create(
            messages=[{"role": "user", "content": prompt}],
            response_model=response_model,
        )


class SentenceTransformerRagasEmbedding(BaseRagasEmbedding):
    """Use the project's existing embedding model for Ragas metrics."""

    def __init__(self, model_name: str):
        super().__init__()
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str, **kwargs) -> list[float]:
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text, **kwargs)
