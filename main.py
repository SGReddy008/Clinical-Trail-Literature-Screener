
from workflow.orchestrator import run_and_deliver
import re
def main():
    print("=" * 60)
    print("CLINICAL TRIAL LITERATURE SCREENER")
    print("=" * 60)

    research_question = input(
        "\nEnter your clinical research question: "
    ).strip()

    if not research_question:
        print("Error: Research question cannot be empty.")
        return

    recipient_email = input(
        "\nEnter the recipient's email address: "
    ).strip()

    if not re.fullmatch(
        r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}',
        recipient_email
    ):
        print("Error: Please enter a valid email address.")
        return

    try:
        result = run_and_deliver(
            research_question=research_question,
            recipient_email=recipient_email
        )

        print("\n" + "=" * 60)
        print("APPLICATION EXECUTION SUMMARY")
        print("=" * 60)

        print("Status:", result["status"])
        print("Email Sent:", result["email_sent"])

    except Exception as error:
        print("\nAn error occurred:", error)


if __name__ == "__main__":
    main()
