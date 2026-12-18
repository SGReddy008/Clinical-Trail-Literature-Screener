
import numpy as np
from sentence_transformers import SentenceTransformer

# Name of the embedding model
MODEL_NAME = "all-MiniLM-L6-v2"

# Store the model so we don't load it repeatedly
_model = None


def get_embedding_model():
    """
    Load the embedding model once and reuse it.
    """
    global _model

    if _model is None:
        print("Loading embedding model...")
        _model = SentenceTransformer(MODEL_NAME)
        print("Embedding model loaded successfully.")

    return _model


def generate_embeddings(texts: list[str]) -> np.ndarray:
    """
    Convert a list of text documents into numerical embeddings.
    """

    if not texts:
        raise ValueError("The text list cannot be empty.")

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings
