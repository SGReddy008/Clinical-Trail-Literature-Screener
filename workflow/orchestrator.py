
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from agents.search_agent import search_literature
from agents.eligibility import screen_studies
from agents.summarizer_agent import summarize_studies
from agents.critic_agent import review_and_revise

from integrations.gmail import authenticate_gmail, send_email


# 1. Shared state used by all graph nodes
class ResearchState(TypedDict, total=False):
    research_question: str
    studies: list[dict]
    screening_results: list[dict]
    included_studies: list[dict]
    summaries: list[dict]
    final_summaries: list[dict]
    failed_summaries: list[dict]


# 2. Search node
def search_node(state: ResearchState) -> dict:
    print("\nLANGGRAPH: SEARCH NODE")

    studies = search_literature(
        research_question=state["research_question"],
        top_k=5,
        max_results=5
    )

    return {"studies": studies}


# 3. Eligibility screening node
def screening_node(state: ResearchState) -> dict:
    print("\nLANGGRAPH: ELIGIBILITY NODE")

    screening_results = screen_studies(
        state["studies"],
        max_workers=1
    )

    included_studies = [
        study
        for study in screening_results
        if study["decision"] == "Include"
    ]

    return {
        "screening_results": screening_results,
        "included_studies": included_studies
    }


# 4. Summarization node
def summarization_node(state: ResearchState) -> dict:
    print("\nLANGGRAPH: SUMMARIZATION NODE")

    summaries, failed_summaries = summarize_studies(
        state["included_studies"]
    )

    return {
        "summaries": summaries,
        "failed_summaries": failed_summaries
    }


# 5. Critic node
def critic_node(state: ResearchState) -> dict:
    print("\nLANGGRAPH: CRITIC NODE")

    study_lookup = {
        study["record_id"]: study
        for study in state["included_studies"]
    }

    final_summaries = []

    for summary in state["summaries"]:
        study = study_lookup[summary["record_id"]]

        reviewed_result = review_and_revise(
            summary,
            study
        )

        final_summaries.append(reviewed_result)

    return {"final_summaries": final_summaries}


# 6. Conditional routing after literature search
def route_after_search(state: ResearchState) -> str:
    if not state.get("studies"):
        print("No studies found.")
        return "end"

    return "screen"


# 7. Conditional routing after eligibility screening
def route_after_screening(state: ResearchState) -> str:
    if not state.get("included_studies"):
        print("No eligible studies available.")
        return "end"

    return "summarize"


# 8. Build the LangGraph workflow
def build_research_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("search", search_node)
    graph.add_node("screen", screening_node)
    graph.add_node("summarize", summarization_node)
    graph.add_node("critic", critic_node)

    graph.add_edge(START, "search")

    graph.add_conditional_edges(
        "search",
        route_after_search,
        {
            "screen": "screen",
            "end": END
        }
    )

    graph.add_conditional_edges(
        "screen",
        route_after_screening,
        {
            "summarize": "summarize",
            "end": END
        }
    )

    graph.add_edge("summarize", "critic")
    graph.add_edge("critic", END)

    return graph.compile()


# 9. Execute the compiled graph
research_graph = build_research_graph()


def run_research_graph(research_question: str) -> dict:
    if not research_question.strip():
        raise ValueError("Research question cannot be empty.")

    return research_graph.invoke({
        "research_question": research_question
    })



def run_research_workflow(research_question: str) -> dict:
    """
    Compatibility wrapper that executes the LangGraph workflow
    and returns the original application result structure.
    """

    result = run_research_graph(research_question)

    studies = result.get("studies", [])
    screening_results = result.get("screening_results", [])
    final_summaries = result.get("final_summaries", [])
    failed_summaries = result.get("failed_summaries", [])

    return {
        "research_question": research_question,
        "total_studies": len(studies),
        "screening_results": screening_results,
        "final_summaries": final_summaries,
        "failed_summaries": failed_summaries
    }

def request_human_approval(results: dict) -> bool:
    print("\n" + "=" * 50)
    print("HUMAN REVIEW AND APPROVAL")
    print("=" * 50)

    print("\nResearch Question:")
    print(results["research_question"])

    print("\nScreening Overview:")

    for study in results.get("screening_results", []):
        print("\nRecord ID:", study.get("record_id"))
        print("Title:", study.get("title"))
        print("Evidence Source:", study.get("evidence_source"))
        print("Decision:", study.get("decision"))
        print("Reasons:", study.get("reasons", []))
        print("Missing Details:", study.get("missing_details", []))

    print("\nFinal Summaries:")

    for item in results.get("final_summaries", []):
        print("\n", item["final_summary"])
        print("Critic Status:", item["final_review"]["status"])

    print("\nDo you approve sending these results by email?")

    while True:
        choice = input("Enter yes or no: ").strip().lower()

        if choice in ("yes", "y"):
            print("Human approval granted.")
            return True

        if choice in ("no", "n"):
            print("Human approval rejected. Email delivery cancelled.")
            return False

        print("Invalid choice. Please enter yes or no.")



def build_email_report(results: dict) -> str:
    lines = [
        "CLINICAL TRIAL LITERATURE SCREENING REPORT",
        "=" * 65,
        "",
        f"Research Question: {results['research_question']}",
        f"Total Studies Retrieved: {results['total_studies']}",
        "",
        "1. SCREENING OVERVIEW",
        "-" * 65
    ]

    screening_results = results.get("screening_results", [])

    decisions = {
        "Include": 0,
        "Exclude": 0,
        "Needs Review": 0
    }

    for study in screening_results:
        decision = study.get("decision", "Unknown")
        if decision in decisions:
            decisions[decision] += 1

    for decision, count in decisions.items():
        lines.append(f"{decision}: {count}")

    source_groups = {
        "real_published_literature": "REAL PUBLISHED LITERATURE",
        "synthetic_dataset": "SYNTHETIC TEST RECORDS"
    }

    lines.extend(["", "2. ELIGIBILITY SCREENING DETAILS"])

    for source, heading in source_groups.items():
        lines.extend(["", heading, "-" * 65])

        source_studies = [
            study for study in screening_results
            if study.get("evidence_source") == source
        ]

        if not source_studies:
            lines.append("No records.")
            continue

        for study in source_studies:
            lines.extend([
                "",
                f"Record ID: {study.get('record_id', 'Unknown')}",
                f"Title: {study.get('title', 'Not available')}",
                f"Decision: {study.get('decision', 'Unknown')}",
                f"Reasons: {', '.join(study.get('reasons', [])) or 'None'}",
                f"Missing Details: {', '.join(study.get('missing_details', [])) or 'None'}"
            ])

            for evidence in study.get("evidence", []):
                if isinstance(evidence, dict):
                    lines.append(
                        f"Evidence ({evidence.get('criterion', 'Unknown')}): "
                        f"{evidence.get('quote', 'Not available')}"
                    )

    lines.extend([
        "",
        "3. FINAL STUDY SUMMARIES",
        "=" * 65
    ])

    for source, heading in source_groups.items():
        lines.extend(["", heading])

        source_summaries = [
            item for item in results.get("final_summaries", [])
            if item.get("final_summary", {}).get("evidence_source") == source
        ]

        if not source_summaries:
            lines.append("No eligible summaries.")
            continue

        for item in source_summaries:
            summary = item["final_summary"]
            review = item.get("final_review", {})
            initial_review = item.get("initial_review", {})
            revision_attempted = item.get("revision_attempted", False)

            lines.extend([
                "",
                f"Record ID: {summary.get('record_id')}",
                f"Title: {summary.get('title')}",
                f"Population: {summary.get('population')}",
                f"Sample Size: {summary.get('sample_size')}",
                f"Intervention: {summary.get('intervention')}",
                f"Comparison: {summary.get('comparison')}",
                f"Cardiovascular Outcomes: {summary.get('cardiovascular_outcomes')}",
                f"Main Findings: {summary.get('main_findings')}",
                f"Initial Critic Review Status: {initial_review.get('status', 'Unknown')}",
                f"Revision Attempted: {'Yes' if revision_attempted else 'No'}",
                f"Final Critic Review Status: {review.get('status', 'Unknown')}",
                "Study Limitations:"
            ])

            for limitation in summary.get("limitations", []):
                lines.append(f"- {limitation}")

            if not summary.get("limitations"):
                lines.append("- No limitations reported in the summary.")

            lines.append("Supporting Evidence:")

            for quote in summary.get("supporting_evidence", []):
                lines.append(f"- {quote}")

            for issue in (
                "unsupported_claims",
                "contradictions",
                "missing_context",
                "feedback"
            ):
                values = review.get(issue, [])
                if values:
                    lines.append(f"{issue.replace('_', ' ').title()}:")
                    lines.extend(f"- {value}" for value in values)

    failed_summaries = results.get("failed_summaries", [])

    lines.extend([
        "",
        "4. SUMMARIZATION FAILURE DETAILS",
        "=" * 65,
        f"Finalized summaries in this report: {len(results.get('final_summaries', []))}",
        f"Failed summarization attempts: {len(failed_summaries)}"
    ])

    if failed_summaries:
        for failed in failed_summaries:
            lines.extend([
                "",
                f"Record ID: {failed.get('record_id', 'Unknown')}",
                (f"Failure: Summarization could not be completed. "
                f"Technical details: {failed.get('error', 'Unknown error')[:300]}")
            ])
    else:
        lines.append("No summarization failures.")

    lines.extend([
        "",
        "=" * 65,
        "END OF REPORT",
        "",
        "Note: Synthetic test records are fictional and are not real clinical evidence."
    ])

    return "\n".join(lines)



def run_and_deliver(
    research_question: str,
    recipient_email: str
) -> dict:

    # Step 1: Execute the research workflow
    results = run_research_workflow(research_question)

    # Step 2: Stop if no finalized summaries were produced
    if not results["final_summaries"]:
        failed_summaries = results.get("failed_summaries", [])

        if failed_summaries:
            print(
                f"All summarization attempts failed: "
                f"{len(failed_summaries)} failure(s)."
            )
        else:
            print("No summaries available.")

        print("Email will not be sent.")

        return {
            "status": (
                "summarization_failed"
                if failed_summaries
                else "no_results"
            ),
            "email_sent": False,
            "failed_summaries": failed_summaries
        }

    # Step 3: Request human approval
    approved = request_human_approval(results)

    if not approved:
        return {
            "status": "rejected",
            "email_sent": False
        }

    # Step 4: Generate the email report
    print("\nPreparing detailed research report...")
    email_body = build_email_report(results)

    # Step 5: Authenticate with Gmail
    service = authenticate_gmail()

    # Step 6: Send the approved report
    send_email(
        to_email=recipient_email,
        subject="Clinical Trial Literature Screening Report",
        body=email_body,
        service=service
    )

    return {
        "status": "sent",
        "email_sent": True
    }
