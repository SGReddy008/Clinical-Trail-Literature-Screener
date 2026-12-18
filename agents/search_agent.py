
import json
from pathlib import Path

from integrations.pubmed import build_pubmed_query, search_pubmed
from rag.vector_store import build_vector_store, search_vector_store


def load_synthetic_records() -> list[dict]:
    """
    Load synthetic clinical abstracts from the project dataset.
    """

    # Locate the project root directory
    project_root = Path(__file__).resolve().parent.parent

    # Construct the dataset path
    dataset_path = (
        project_root / "data" / "synthetic_clinical_abstracts.json"
    )

    # Load the JSON dataset
    with open(dataset_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Extract the records
    records = data.get("records", [])

    if not records:
        raise ValueError("No synthetic clinical records found.")

    print(f"Loaded {len(records)} synthetic clinical records.")

    return records





def search_synthetic_literature(
    research_question: str,
    top_k: int = 3
) -> list[dict]:
    """
    Search the local synthetic clinical literature
    using the FAISS vector store.
    """

    if not research_question.strip():
        raise ValueError("Research question cannot be empty.")

    # Load synthetic records
    records = load_synthetic_records()

    # Build the FAISS vector store
    index = build_vector_store(records)

    # Retrieve relevant abstracts
    results = search_vector_store(
        query=research_question,
        index=index,
        records=records,
        top_k=top_k
    )

    # Label the source clearly
    for result in results:
        result["evidence_source"] = "synthetic_dataset"

    return results


def search_real_literature(
    research_question: str,
    max_results: int = 10
) -> list[dict]:
    """
    Retrieve real published clinical literature from PubMed.
    """

    if not research_question.strip():
        raise ValueError("Research question cannot be empty.")

    build_pubmed_query()

    results = search_pubmed(
    research_question=research_question,
    max_results=max_results
    )

    for result in results:
        result["evidence_source"] = "real_published_literature"

    return results



def search_literature(
    research_question: str,
    top_k: int = 3,
    max_results: int = 10
) -> list[dict]:
    """
    Retrieve literature from both synthetic and real sources.
    """

    if not research_question.strip():
        raise ValueError("Research question cannot be empty.")

    print("\nSearching synthetic literature...")

    synthetic_results = search_synthetic_literature(
        research_question=research_question,
        top_k=top_k
    )

    print("\nSearching real published literature...")

    real_results = search_real_literature(
        research_question=research_question,
        max_results=max_results
    )

    combined_results = synthetic_results + real_results

    print("\nLiterature retrieval completed.")
    print(f"Synthetic records: {len(synthetic_results)}")
    print(f"Real records: {len(real_results)}")
    print(f"Total records: {len(combined_results)}")

    return combined_results