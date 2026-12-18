
import faiss
import numpy as np

from rag.embeddings import generate_embeddings


def build_vector_store(records: list[dict]):
    """
    Convert clinical abstracts into embeddings
    and store them in a FAISS index.
    """

    if not records:
        raise ValueError("No records provided.")

    # Extract abstract text from each record
    texts = []

    for record in records:
        if not record.get("abstract"):
            raise ValueError(
                f"Missing abstract in record: {record.get('record_id')}"
            )

        texts.append(record["abstract"])

    # Generate embeddings
    embeddings = generate_embeddings(texts)

    # FAISS requires float32 vectors
    embeddings = np.ascontiguousarray(
        embeddings.astype(np.float32)
    )

    # Create FAISS index using inner product
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to the index
    index.add(embeddings)

    print(f"Vector store created with {index.ntotal} records.")

    return index


def search_vector_store(
    query: str,
    index,
    records: list[dict],
    top_k: int = 3
) -> list[dict]:
    """
    Retrieve the most relevant clinical abstracts
    for a given research question.
    """

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if index.ntotal == 0:
        return []

    if index.ntotal != len(records):
        raise ValueError(
            "Number of FAISS vectors does not match the records."
        )

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Convert the research question into an embedding
    query_embedding = generate_embeddings([query])

    query_embedding = np.ascontiguousarray(
        query_embedding.astype(np.float32)
    )

    # Search for the closest vectors
    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_embedding, k)

    results = []

    # Map retrieved vector positions back to original records
    for score, idx in zip(scores[0], indices[0]):

        record = records[int(idx)]

        results.append({
            **record,
            "similarity_score": float(score)
        })

    return results
