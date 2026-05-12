import hashlib
import math
import re
from typing import Protocol

import httpx


class EmbeddingError(Exception):
    pass


class Embedder(Protocol):
    mode: str
    threshold: float

    def embed(self, texts: list[str]) -> list[list[float]]: ...


STOP = frozenset("a an the and i my to is it for on after when we our of in".split())
ALIASES = {
    "charged": "charge", "charges": "charge", "billing": "charge", "payment": "charge", "payments": "charge",
    "twice": "duplicate", "double": "duplicate", "duplicates": "duplicate", "signin": "login",
    "authentication": "login", "timeouts": "timeout", "crashes": "crash", "crashed": "crash",
    "exporting": "export", "exports": "export", "reports": "report",
}


class LocalEmbedder:
    """Deterministic lexical embeddings for the offline example."""

    mode = "local lexical demo"
    threshold = 0.55

    def embed(self, texts: list[str]) -> list[list[float]]:
        output = []
        for text in texts:
            vector = [0.0] * 256
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if word in STOP:
                    continue
                token = ALIASES.get(word, word)
                index = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=2).digest(), "big") % len(vector)
                vector[index] += 1
            output.append(vector)
        return output


class OpenAIEmbedder:
    mode = "OpenAI semantic embeddings"
    threshold = 0.70

    def __init__(self, api_key: str, *, client: httpx.Client | None = None):
        self.key = api_key
        self.client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            if self.client is not None:
                return self._request(self.client, texts)
            with httpx.Client(timeout=45) as client:
                return self._request(client, texts)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            raise EmbeddingError("Semantic embedding provider request failed") from error

    def _request(self, client: httpx.Client, texts: list[str]) -> list[list[float]]:
        result = []
        for start in range(0, len(texts), 64):
            batch = texts[start:start + 64]
            response = client.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": "text-embedding-3-small", "input": batch},
            )
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
            if [row["index"] for row in rows] != list(range(len(batch))):
                raise EmbeddingError("Invalid semantic embedding response")
            result.extend(row["embedding"] for row in rows)
        return result


def normalize(vector: list[float]) -> list[float]:
    magnitude = math.sqrt(sum(x * x for x in vector))
    return [x / magnitude for x in vector] if magnitude else vector
