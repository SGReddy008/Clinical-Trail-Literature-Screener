from workflow import orchestrator


def test_no_results_does_not_send_email(monkeypatch):
    monkeypatch.setattr(
        orchestrator,
        "run_research_workflow",
        lambda question: {"final_summaries": []}
    )

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Approval or Gmail should not be called.")

    monkeypatch.setattr(
        orchestrator, "request_human_approval", unexpected_call
    )
    monkeypatch.setattr(
        orchestrator, "authenticate_gmail", unexpected_call
    )
    monkeypatch.setattr(
        orchestrator, "send_email", unexpected_call
    )

    result = orchestrator.run_and_deliver(
        "Metformin and cardiovascular outcomes",
        "research@example.com"
    )

    assert result["status"] == "no_results"
    assert result["email_sent"] is False


def test_rejected_report_does_not_send_email(monkeypatch):
    monkeypatch.setattr(
        orchestrator,
        "run_research_workflow",
        lambda question: {"final_summaries": [{"record_id": "SYN001"}]}
    )
    monkeypatch.setattr(
        orchestrator, "request_human_approval", lambda results: False
    )

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Gmail should not be called.")

    monkeypatch.setattr(
        orchestrator, "authenticate_gmail", unexpected_call
    )
    monkeypatch.setattr(
        orchestrator, "send_email", unexpected_call
    )

    result = orchestrator.run_and_deliver(
        "Metformin and cardiovascular outcomes",
        "research@example.com"
    )

    assert result["status"] == "rejected"
    assert result["email_sent"] is False


def test_approved_report_sends_email(monkeypatch):
    results = {"final_summaries": [{"record_id": "SYN001"}]}
    fake_service = object()
    sent_emails = []

    monkeypatch.setattr(
        orchestrator,
        "run_research_workflow",
        lambda question: results
    )
    monkeypatch.setattr(
        orchestrator, "request_human_approval", lambda results: True
    )
    monkeypatch.setattr(
        orchestrator, "build_email_report", lambda results: "Test report"
    )
    monkeypatch.setattr(
        orchestrator, "authenticate_gmail", lambda: fake_service
    )
    monkeypatch.setattr(
        orchestrator,
        "send_email",
        lambda **kwargs: sent_emails.append(kwargs)
    )

    result = orchestrator.run_and_deliver(
        "Metformin and cardiovascular outcomes",
        "research@example.com"
    )

    assert result["status"] == "sent"
    assert result["email_sent"] is True
    assert len(sent_emails) == 1
    assert sent_emails[0]["to_email"] == "research@example.com"
    assert sent_emails[0]["body"] == "Test report"
    assert sent_emails[0]["service"] is fake_service




def test_search_failure_does_not_send_email(monkeypatch):
    def failing_search(*args, **kwargs):
        raise RuntimeError("PubMed API unavailable")

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Gmail must not be called after search failure.")

    monkeypatch.setattr(
        orchestrator, "search_literature", failing_search
    )
    monkeypatch.setattr(
        orchestrator, "authenticate_gmail", unexpected_call
    )
    monkeypatch.setattr(
        orchestrator, "send_email", unexpected_call
    )

    import pytest

    with pytest.raises(RuntimeError, match="PubMed API unavailable"):
        orchestrator.run_and_deliver(
            "Metformin and cardiovascular outcomes",
            "research@example.com"
        )


def test_summarization_failure_does_not_send_email(monkeypatch):
    failed_summaries = [
        {
            "record_id": "SYN001",
            "error": "Invalid response schema"
        }
    ]

    monkeypatch.setattr(
        orchestrator,
        "run_research_workflow",
        lambda question: {
            "final_summaries": [],
            "failed_summaries": failed_summaries
        }
    )

    def unexpected_call(*args, **kwargs):
        raise AssertionError(
            "Approval or Gmail should not be called after summarization failure."
        )

    monkeypatch.setattr(
        orchestrator, "request_human_approval", unexpected_call
    )
    monkeypatch.setattr(
        orchestrator, "authenticate_gmail", unexpected_call
    )
    monkeypatch.setattr(
        orchestrator, "send_email", unexpected_call
    )

    result = orchestrator.run_and_deliver(
        "Metformin and cardiovascular outcomes",
        "research@example.com"
    )

    assert result["status"] == "summarization_failed"
    assert result["email_sent"] is False
    assert result["failed_summaries"] == failed_summaries
