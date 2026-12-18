
import pytest
import main


@pytest.mark.parametrize(
    "email",
    [
        "invalid-email",
        "user@domain",
        "user name@example.com",
        "user@.com",
        "user@example",
    ],
)
def test_invalid_email_is_rejected(monkeypatch, capsys, email):
    inputs = iter([
        "Metformin and cardiovascular outcomes",
        email,
    ])

    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Workflow should not run for invalid email.")

    monkeypatch.setattr(main, "run_and_deliver", unexpected_call)

    main.main()

    captured = capsys.readouterr()
    assert "Please enter a valid email address." in captured.out


def test_valid_email_reaches_workflow(monkeypatch, capsys):
    inputs = iter([
        "Metformin and cardiovascular outcomes",
        "research@example.com",
    ])

    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    calls = []

    def fake_workflow(**kwargs):
        calls.append(kwargs)
        return {"status": "rejected", "email_sent": False}

    monkeypatch.setattr(main, "run_and_deliver", fake_workflow)

    main.main()

    assert len(calls) == 1
    assert calls[0]["recipient_email"] == "research@example.com"
