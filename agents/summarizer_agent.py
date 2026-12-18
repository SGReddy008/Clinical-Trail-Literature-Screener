from typing import Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field


class StudySummary(BaseModel):
    record_id: str = Field(
        description="Unique identifier of the study."
    )

    title: str = Field(
        description="Title of the study."
    )

    evidence_source: Literal[
        "real_published_literature",
        "synthetic_dataset"
    ] = Field(
        description="Identifies whether the study is real or synthetic."
    )

    population: str = Field(
        description="Description of the study population."
    )

    sample_size: int | None = Field(
        description="Total number of participants."
    )

    intervention: str = Field(
        description="Treatment or intervention evaluated."
    )

    comparison: str = Field(
        description="Control group or comparison treatment."
    )

    cardiovascular_outcomes: str = Field(
        description="Cardiovascular outcomes investigated."
    )

    main_findings: str = Field(
        description="Main findings reported in the study."
    )

    supporting_evidence: list[str] = Field(
        description="Supporting statements copied from the abstract."
    )

    limitations: list[str] = Field(
        default_factory=list,
        description=(
            "Important limitations or missing information in the "
            "abstract, such as unavailable p-values, confidence "
            "intervals, baseline characteristics, or outcome data. "
            "Do not invent limitations. Return an empty list if "
            "no important limitations are identified."
        )
    )


load_dotenv(override=True)

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    reasoning_effort="low",
    reasoning_format="hidden"
)

structured_llm = llm.with_structured_output(
    StudySummary,
    method="json_schema",
    strict=True
)


def summarize_study(study: dict) -> dict:
    """
    Generate a structured summary for an eligible study.
    """

    if study.get("decision") != "Include":
        raise ValueError(
            "Only studies marked Include can be summarized."
        )

    abstract = study.get("abstract", "")

    if not abstract.strip():
        raise ValueError("The study abstract cannot be empty.")

    prompt = f"""
    You are a clinical literature summarization assistant.

    Summarize the following eligible research study.

    Instructions:

    1. Use only information explicitly reported in the abstract.
    2. Do not invent missing study details or results.
    3. Identify the study population and sample size.
    4. Describe the intervention and comparison groups.
    5. Describe the cardiovascular outcomes investigated.
    6. Report the main findings accurately.
    7. If the abstract describes only study design or baseline
       characteristics, explicitly state that outcome results
       are not reported in this abstract.
    8. Include short, exact supporting quotations from the abstract.
    9. Preserve the distinction between real and synthetic evidence.
    10. Do not present synthetic studies as real clinical evidence.
    11. Identify important limitations and missing information in the abstract.
        Always return the limitations field as a list. If no important
        limitations are identified, return an empty list [].
    12. Explicitly mention when statistical measures, such as p-values
        or confidence intervals, are not reported. Do not infer statistical
        significance from event counts alone.

    Study information:
    Record ID: {study.get("record_id")}
    Title: {study.get("title")}
    Evidence source: {study.get("evidence_source")}
    Publication year: {study.get("publication_year")}

    Abstract:
    {abstract}
    """

    result = structured_llm.invoke(prompt)

    return result.model_dump()



def summarize_studies(studies: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Summarize eligible studies independently.

    A failure in one study does not stop the remaining studies.
    """

    included_studies = [
        study for study in studies
        if study.get("decision") == "Include"
    ]

    if not included_studies:
        print("No eligible studies available for summarization.")
        return [], []

    summaries = []
    failed_studies = []

    for study in included_studies:
        record_id = study.get("record_id", "Unknown")
        print(f"Summarizing: {record_id}")

        try:
            summary = summarize_study(study)
            summaries.append(summary)

        except Exception as error:
            print(
                f"Summarization failed for {record_id}: {error}"
            )
            failed_studies.append({
                "record_id": record_id,
                "error": str(error)
            })

    print(
        f"Successfully summarized {len(summaries)} "
        f"out of {len(included_studies)} eligible studies."
    )

    if failed_studies:
        print(f"Failed summaries: {len(failed_studies)}")
        for failed in failed_studies:
            print(
                f"- {failed['record_id']}: {failed['error']}"
            )

    return summaries, failed_studies
