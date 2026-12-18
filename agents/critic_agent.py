import json
from typing import Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from agents.summarizer_agent import StudySummary


class CriticReview(BaseModel):
    status: Literal["Approved", "Needs Revision"] = Field(
        description="Whether the summary is acceptable."
    )

    unsupported_claims: list[str] = Field(
        description="Claims not supported by the original abstract."
    )

    contradictions: list[str] = Field(
        description="Statements that contradict the original abstract."
    )

    missing_context: list[str] = Field(
        description="Important information missing from the summary."
    )

    feedback: list[str] = Field(
        description="Specific recommendations for improving the summary."
    )



load_dotenv(override=True)

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    reasoning_effort="low",
    reasoning_format="hidden"
)

structured_llm = llm.with_structured_output(
    CriticReview,
    method="json_schema",
    strict=True
)

revision_llm = llm.with_structured_output(
    StudySummary,
    method="json_schema",
    strict=True
)



def review_summary(summary: dict, study: dict) -> dict:
    abstract = study.get("abstract", "")

    if not abstract.strip():
        raise ValueError("The original study abstract cannot be empty.")

    prompt = f"""
You are a critical reviewer of clinical research summaries.

Your task is to check whether the generated summary accurately represents
the original study abstract.

ORIGINAL STUDY ABSTRACT:
{abstract}

GENERATED SUMMARY:
{summary}

Review the summary using these rules:

1. Identify claims that are not supported by the abstract.
2. Identify statements that contradict the abstract.
3. Identify important study details missing from the summary.
4. Verify that study design, population, intervention, comparison,
   and outcomes are accurately represented when reported.
5. Do not treat information absent from the abstract as necessarily false.
6. Do not invent study details or clinical findings.
7. Do not identify information explicitly reported in the abstract
   as missing.
8. Recommend specific corrections where necessary.
9. Distinguish genuine limitations from information that is simply
   not relevant or not reported.

Set status to:
- Approved: If the summary is accurate and has no important issues.
- Needs Revision: If unsupported claims, contradictions, or important
  missing context require correction.

Return only the structured review.
"""

    result = structured_llm.invoke(prompt)

    return result.model_dump()



def revise_summary(summary: dict, study: dict, review: dict) -> dict:
    abstract = study.get("abstract", "")

    if not abstract.strip():
        raise ValueError("The original study abstract cannot be empty.")

    prompt = f"""
        You are revising a clinical research summary based on critic feedback.

        ORIGINAL STUDY ABSTRACT:
        {abstract}

        PREVIOUS SUMMARY:
        {json.dumps(summary, indent=2)}

        CRITIC FEEDBACK:
        {json.dumps(review, indent=2)}

        Instructions:
        1. Address EVERY issue identified in the critic feedback.
        2. Verify each critic finding directly against the original abstract.
        3. Remove any limitation or claim that the original abstract disproves.
        4. Correct all contradictions between the summary and original abstract.
        5. Explicitly incorporate missing study design and methodological context
        when supported by the abstract.
        6. Use only information supported by the original abstract.
        7. Do not invent results, statistics, or study details.
        8. Preserve the original study identifier and evidence source.
        9. If information is unavailable, clearly state that it was not reported.
        10. Keep supporting evidence as exact quotations from the abstract.
        11. Update the limitations field to contain only genuine limitations
            or missing information.
        12. Never claim statistical significance unless the abstract explicitly
            reports it.
        13. Before returning, check that every critic feedback item has been
            addressed and that no new contradiction has been introduced.

        Return the revised summary using the required structured format.

        """

    result = revision_llm.invoke(prompt)
    return result.model_dump()



def review_and_revise(summary: dict, study: dict) -> dict:
    review = review_summary(summary, study)

    if review["status"] == "Approved":
        return {
            "final_summary": summary,
            "initial_review": review,
            "final_review": review,
            "revision_attempted": False
        }

    print("Critic requested a revision.")

    revised_summary = revise_summary(
        summary,
        study,
        review
    )

    final_review = review_summary(
        revised_summary,
        study
    )

    return {
        "final_summary": revised_summary,
        "initial_review": review,
        "final_review": final_review,
        "revision_attempted": True
    }

