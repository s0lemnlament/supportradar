import hashlib
import re
import unicodedata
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
            normalized = unicodedata.normalize("NFKC", text).casefold()
            for word in re.findall(r"[^\W_]+", normalized):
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
            rows = response.json()["data"]
            if not isinstance(rows, list) or not all(
                isinstance(row, dict) and type(row.get("index")) is int
                and isinstance(row.get("embedding"), list) for row in rows
            ):
                raise EmbeddingError("Invalid semantic embedding response")
            rows = sorted(rows, key=lambda row: row["index"])
            if [row["index"] for row in rows] != list(range(len(batch))):
                raise EmbeddingError("Invalid semantic embedding response")
            result.extend(row["embedding"] for row in rows)
        return result
