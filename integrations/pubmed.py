
import re
import xml.etree.ElementTree as ET

import requests

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def build_pubmed_query() -> str:
    """
    Build a targeted PubMed query for the project's
    metformin and cardiovascular outcomes research scope.
    """

    intervention = '"metformin"[Title/Abstract]'

    condition = (
        '"type 2 diabetes"[Title/Abstract] '
        'OR "type 2 diabetes mellitus"[Title/Abstract] '
        'OR T2DM[Title/Abstract] '
        'OR "Diabetes Mellitus, Type 2"[MeSH Terms]'
    )

    outcomes = (
        'cardiovascular[Title/Abstract] '
        'OR "cardiovascular events"[Title/Abstract] '
        'OR "myocardial infarction"[Title/Abstract] '
        'OR stroke[Title/Abstract] '
        'OR "heart failure"[Title/Abstract]'
    )

    study_design = '"randomized controlled trial"[Publication Type]'

    query = (
        f"({intervention}) AND "
        f"({condition}) AND "
        f"({outcomes}) AND "
        f"({study_design})"
    )

    return query


def search_pubmed(
    research_question: str,
    max_results: int = 10
) -> list[dict]:
    """
    Search PubMed using its Automatic Term Mapping (ATM)
    and retrieve real published clinical literature records.
    """

    if not research_question.strip():
        raise ValueError("Research question cannot be empty.")

    if max_results <= 0:
        raise ValueError("max_results must be greater than zero.")

    # Stage 1: Search PubMed using ESearch
    search_url = f"{BASE_URL}/esearch.fcgi"

    search_params = {
        "db": "pubmed",
        "term": research_question,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance"
        
    }

    search_response = requests.get(
        search_url,
        params=search_params,
        timeout=30
    )

    search_response.raise_for_status()

    search_data = search_response.json()
    search_result = search_data["esearchresult"]

    # Extract total matching records
    total_count = int(search_result["count"])

    # Extract PubMed's automatic query translation
    query_translation = search_result.get(
        "querytranslation",
        "Translation unavailable"
    )

    print(f"Total PubMed matches: {total_count}")
    print(f"PubMed query translation: {query_translation}")

    # Extract article IDs
    pmids = search_result["idlist"]

    if not pmids:
        print("No matching PubMed articles found.")
        return []

    print(
        f"Retrieved {len(pmids)} PMID(s) "
        f"out of {total_count} matching records."
    )

    # Stage 2: Fetch article details and abstracts
    fetch_url = f"{BASE_URL}/efetch.fcgi"

    fetch_params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml"
    }

    fetch_response = requests.get(
        fetch_url,
        params=fetch_params,
        timeout=30
    )

    fetch_response.raise_for_status()

    root = ET.fromstring(fetch_response.content)

    results = []

    for article in root.findall(".//PubmedArticle"):

        # Extract PMID
        pmid_element = article.find(".//PMID")

        pmid = (
            pmid_element.text
            if pmid_element is not None
            else None
        )

        # Extract article title
        title_element = article.find(".//ArticleTitle")

        title = (
            "".join(title_element.itertext())
            if title_element is not None
            else "Title unavailable"
        )

        # Extract abstract text
        abstract_parts = []

        for abstract_element in article.findall(
            ".//Abstract/AbstractText"
        ):
            section_text = "".join(
                abstract_element.itertext()
            )

            label = abstract_element.attrib.get("Label")

            if label:
                section_text = f"{label}: {section_text}"

            abstract_parts.append(section_text)

        abstract = " ".join(abstract_parts)

        # Extract publication year
        year_element = article.find(
            ".//PubDate/Year"
        )

        if year_element is None:
            year_element = article.find(
                ".//PubDate/MedlineDate"
            )

        publication_year = None

        if year_element is not None and year_element.text:

            year_match = re.search(
                r"\b(19|20)\d{2}\b",
                year_element.text
            )

            if year_match:
                publication_year = int(
                    year_match.group()
                )

        # Extract publication types
        publication_types = [
            element.text
            for element in article.findall(
                ".//PublicationTypeList/PublicationType"
            )
            if element.text
        ]

        if not pmid:
            continue

        # Construct standardized literature record
        results.append({
            "record_id": f"PMID:{pmid}",
            "pmid": pmid,
            "source_type": "pubmed",
            "evidence_source": "real_published_literature",
            "title": title,
            "publication_year": publication_year,
            "publication_types": publication_types,
            "abstract": abstract,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        })

    print(f"Retrieved {len(results)} PubMed records.")

    return results
