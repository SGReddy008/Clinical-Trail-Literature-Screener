# 🧬 Clinical Trial Literature Screener

### AI-Powered Multi-Agent System for Clinical Research Literature Screening

<p align="center">

  ![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
  ![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-orange)
  ![Groq](https://img.shields.io/badge/LLM-Groq-green)
  ![FAISS](https://img.shields.io/badge/Vector%20Database-FAISS-blue)
  ![Tests](https://img.shields.io/badge/Tests-11%20Passed-success)
  ![Status](https://img.shields.io/badge/Status-Working%20Prototype-brightgreen)

</p>

## 📌 1. Project Overview

The **Clinical Trial Literature Screener** is an AI-powered multi-agent application designed to automate important stages of clinical research literature screening.

Given a research question, the application retrieves relevant studies from PubMed and a local synthetic clinical literature dataset. Specialized AI agents then screen studies for eligibility, generate structured summaries, critically evaluate the generated summaries, and present the results for human approval before email delivery.

The project demonstrates how Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), vector databases, and multi-agent orchestration can work together in a clinical literature screening workflow.

**The primary objective is to reduce repetitive literature screening work while maintaining transparency, evidence traceability, and human oversight.**

> ⚠️ This is an educational and demonstration prototype. It is not a validated systematic review tool and must not be used as the sole basis for clinical or treatment decisions.

---

## 🎯 2. Key Features

- 🔎 **Literature Retrieval:** Retrieves clinical literature from PubMed using NCBI E-utilities.
- 📚 **Local RAG Retrieval:** Retrieves synthetic clinical abstracts using Sentence Transformers and FAISS.
- 🤖 **Multi-Agent Architecture:** Uses specialized agents for searching, eligibility screening, summarization, and critical evaluation.
- 📋 **Eligibility Classification:** Classifies studies as Include, Exclude, or Needs Review.
- 📝 **Structured Summarization:** Generates structured summaries containing study details, findings, limitations, and supporting evidence.
- 🔍 **Critic Agent:** Evaluates summaries for unsupported claims, contradictions, and missing information.
- 🔄 **Bounded Revision:** Allows a summary to be revised and reviewed again when necessary.
- 👤 **Human-in-the-Loop:** Requires human approval before email delivery.
- 📧 **Gmail Integration:** Delivers the final screening report through Gmail.
- 📊 **Workflow Monitoring:** Supports LangSmith tracing for observing agent execution and LLM interactions.
- 🧪 **Automated Testing:** Includes pytest-based tests for application and workflow behavior.

---

## 🏗️ 3. System Architecture

The application follows a modular multi-agent architecture coordinated using LangGraph.

Each agent has a specialized responsibility, while the orchestrator manages the overall workflow and passes information between agents.

### Multi-Agent Workflow Diagram

```mermaid
flowchart TD
    A([User Research Question]) --> B[LangGraph Orchestrator]

    B --> C[Search / Retrieval Agent]

    C --> D[PubMed API - Real Literature]
    C --> E[FAISS + RAG - Synthetic Dataset]

    D --> F[Eligibility Screening Agent]
    E --> F

    F --> G{Screening Decision}

    G -->|Include| H[Summarizer Agent]
    G -->|Exclude| I[Excluded Studies]
    G -->|Needs Review| J[Human Review]

    H --> K[Critic Agent]

    K --> L{Critic Evaluation}

    L -->|Approved| M[Human Approval]
    L -->|Needs Revision| N[Bounded Summary Revision]

    N --> K

    M -->|Approve| O[Gmail Delivery]
    M -->|Reject| P([Delivery Cancelled])

    B -.-> Q[LangSmith Monitoring]
    C -.-> Q
    F -.-> Q
    H -.-> Q
    K -.-> Q

    style B fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style H fill:#dcfce7,stroke:#16a34a,color:#14532d
    style K fill:#fef3c7,stroke:#d97706,color:#78350f
    style M fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style O fill:#dcfce7,stroke:#16a34a,color:#14532d
```

### Workflow Explanation

1. The user submits a clinical research question.
2. The LangGraph orchestrator initializes and coordinates the workflow.
3. The Search Agent retrieves studies from PubMed and the local synthetic dataset.
4. The Eligibility Agent screens the retrieved studies.
5. Eligible studies are passed to the Summarizer Agent.
6. The Critic Agent evaluates the generated summaries.
7. If necessary, the summary undergoes a bounded revision and another critic review.
8. The results are presented for human approval.
9. If approved, the Gmail integration delivers the final report.

LangSmith monitoring can be used to observe workflow execution and investigate failures.

---

## 🤖 4. Multi-Agent Components

| Agent | File | Responsibility |
|---|---|---|
| Search Agent | `agents/search_agent.py` | Retrieves literature from PubMed and the local dataset. |
| Eligibility Agent | `agents/eligibility.py` | Evaluates studies against predefined screening criteria. |
| Summarizer Agent | `agents/summarizer_agent.py` | Generates structured summaries of eligible studies. |
| Critic Agent | `agents/critic_agent.py` | Evaluates summaries and identifies unsupported information. |

### Supporting Components

| Component | File | Responsibility |
|---|---|---|
| Embeddings | `rag/embeddings.py` | Generates text embeddings. |
| Vector Store | `rag/vector_store.py` | Performs semantic retrieval using FAISS. |
| Orchestrator | `workflow/orchestrator.py` | Coordinates the complete workflow. |
| PubMed Integration | `integrations/pubmed.py` | Connects to PubMed E-utilities. |
| Gmail Integration | `integrations/gmail.py` | Handles email authentication and delivery. |
| Application Entry | `main.py` | Starts the application. |

---

## ⚙️ 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core programming language |
| LangGraph | Multi-agent workflow orchestration |
| LangChain | LLM integration framework |
| Groq | LLM inference |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector similarity search |
| Pydantic | Structured data validation |
| PubMed E-utilities | Clinical literature retrieval |
| Gmail API | Email delivery |
| LangSmith | LLM monitoring and tracing |
| Pytest | Automated testing |

---

## 📋 6. Screening Rules and Design Rationale

The Eligibility Screening Agent evaluates retrieved studies using predefined demonstration criteria.

Each study receives one of three classifications:

| Classification | Meaning |
|---|---|
| 🟢 Include | Meets the configured eligibility criteria. |
| 🔴 Exclude | Does not meet the configured eligibility criteria. |
| 🟡 Needs Review | Available information is insufficient or unclear. |

The demonstration screening considers factors such as:

- Population relevance.
- Intervention relevance.
- Study design.
- Outcome relevance.
- Publication date.
- Availability of relevant study information.

The exact criteria and thresholds are implemented in the eligibility module.

### Why a Multi-Agent Architecture?

A single LLM prompt could potentially perform retrieval, screening, summarization, and evaluation together.

However, this would combine multiple responsibilities into one operation.

A multi-agent architecture was selected because it provides:

- Separation of responsibilities.
- Easier debugging and maintenance.
- Independent evaluation of generated summaries.
- Better visibility into intermediate results.
- More controlled handling of failures.
- Human oversight before external actions.

---

## 📂 7. Project Structure

```text
clinical-trial-screener/
│
├── data/
│   └── synthetic_clinical_abstracts.json
│
├── agents/
│   ├── search_agent.py
│   ├── eligibility.py
│   ├── summarizer_agent.py
│   └── critic_agent.py
│
├── rag/
│   ├── embeddings.py
│   └── vector_store.py
│
├── workflow/
│   └── orchestrator.py
│
├── integrations/
│   ├── pubmed.py
│   └── gmail.py
│
├── tests/
│   ├── test_main.py
│   ├── test_orchestrator.py
│   └── test_screening.py
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

**Note:** The actual project also requires local configuration and Gmail OAuth credentials, which must not be committed to the repository.

---

## 🚀 8. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Internet connection.
- Groq API key.
- Google Cloud project with Gmail API enabled, if email delivery is required.
- Google OAuth credentials for Gmail authentication.

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd clinical-trial-screener
```

Alternatively, extract the ZIP file and open the project directory.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```cmd
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file using `.env.example` as a template.

Example:

```env
GOOGLE_API_KEY=
GROQ_API_KEY=

LANGCHAIN_TRACING_V2=false
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=clinical-trial-screener

GMAIL_CREDENTIALS_FILE=credentials.json
GMAIL_TOKEN_FILE=token.json
```

Add the required API keys locally.

For Gmail delivery, configure the Google OAuth credentials file and authorize the application.

**Never upload actual API keys, OAuth credentials, or generated access tokens to GitHub.**

### Step 5: Run the Application

```bash
python main.py
```

Enter a research question and follow the terminal instructions to review screening results and approve or reject email delivery.

---

## 📦 9. Dependencies

The project dependencies are maintained in `requirements.txt`.

Major packages include:

```text
langgraph
langchain
langchain-google-genai
sentence-transformers
faiss-cpu
pydantic
python-dotenv
requests
rich
pytest
langsmith
langchain-groq
google-auth
google-auth-oauthlib
google-api-python-client
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## 🧪 10. Testing and Evaluation

Automated testing was performed using pytest.

Command:

```bash
python -m pytest -v
```

### Automated Test Results

| Test Module | Tests Passed |
|---|---:|
| `test_main.py` | 6 |
| `test_orchestrator.py` | 5 |
| **Total** | **11** |

<details>
<summary><strong>Test coverage and scenarios</strong></summary>

The automated tests cover:

- Email validation.
- Main application workflow behavior.
- No-results handling.
- Human approval and rejection.
- Search failure handling.
- Summarization failure handling.
- Prevention of email delivery when no finalized summaries are available.

External services are mocked during automated tests to avoid unnecessary API calls and actual email delivery.

</details>

### Live End-to-End Demonstration

A live execution was performed using the research question:

> What are the effects of metformin on cardiovascular outcomes in adults with type 2 diabetes?

The application retrieved and processed studies through the complete multi-agent workflow.

| Evaluation Metric | Observed Result |
|---|---:|
| Synthetic studies retrieved | 8 |
| PubMed studies retrieved | 8 |
| Total studies retrieved | 16 |
| Included studies | 3 |
| Excluded studies | 11 |
| Needs Review | 2 |
| Finalized summaries | 3 |
| Critic-approved summaries | 3 |
| Email delivery | Successful after approval |

**Important evidence qualification:** All three included studies in this demonstration were synthetic records. No real PubMed study was included in the final summaries. Synthetic records are fictional test data and do not represent clinical evidence.

---

## 📊 11. Monitoring and Tracing

The project supports LangSmith integration for workflow monitoring.

Tracing can help investigate:

- Agent execution.
- LLM interactions.
- Workflow progression.
- Errors and failed operations.
- Summary generation and critic evaluation.

LangSmith tracing requires valid environment configuration and credentials.

---

## 🔧 12. Improvement Implemented After Testing

Testing revealed that summarization failures needed more explicit handling.

An improvement was implemented in the workflow to track failed summarization attempts separately from successful summaries.

The improved workflow:

- Records failed summarization attempts.
- Preserves failure details.
- Separates successful and failed results.
- Prevents email delivery when no finalized summaries are available.
- Includes an automated test for this failure scenario.

This improves reliability and prevents incomplete results from being delivered as a successful report.

---

## ⚠️ 13. Failure Investigated

During the live PubMed demonstration, evidence quote validation generated warnings for some retrieved records.

This highlighted an important issue: LLM-generated evidence quotations must correspond to the original abstract rather than simply sound plausible.

The issue was identified during testing. Evidence validation and retrieval quality remain areas for further improvement.

This investigation reinforced the importance of evidence traceability in AI-assisted clinical literature screening.

---

## 🔄 14. Alternative Architecture Considered

An alternative design would use a single LLM call to perform the entire literature screening process.

However, the project uses specialized agents coordinated through LangGraph.

This approach was selected because it separates retrieval, screening, summarization, and critical evaluation into independently understandable stages.

The modular design makes the application easier to debug, test, monitor, and extend.

---

## 🚧 15. Limitations

- Screening decisions depend on retrieved information and LLM outputs.
- PubMed retrieval quality depends on search-query construction.
- Abstract-only screening may miss information available in full-text articles.
- Evidence quote validation can reject paraphrased or imperfectly matched quotations.
- Synthetic clinical abstracts are fictional demonstration records.
- The predefined eligibility criteria are demonstration rules, not validated clinical guidelines.
- LLM-generated summaries require human verification.
- API quotas, rate limits, and service availability can affect execution.
- Gmail delivery requires valid OAuth credentials and user authorization.
- The application has not been clinically validated.

The system must not be used as the sole basis for medical, treatment, or clinical research decisions.

---

## 🔮 16. Future Improvements

Potential future enhancements include:

- Improving PubMed query construction.
- Improving retrieval relevance.
- Strengthening evidence quotation validation.
- Improving eligibility classification.
- Optimizing LLM API request consumption.
- Expanding the evaluation dataset.
- Adding more comprehensive evaluation metrics.
- Improving monitoring and failure reporting.
- Supporting full-text article retrieval where permitted.

---

## 🔐 17. Security Considerations

The following files must remain private and must never be included in the submitted repository or ZIP:

```text
.env
credentials.json
token.json
tokens.json
```

The submission should contain `.env.example` with placeholder values instead of real secrets.

The virtual environment, Python cache files, and generated authentication tokens should also be excluded.

The `.gitignore` file is configured to help prevent accidental inclusion of these files.

---

## 🤝 18. AI Coding Assistance Disclosure

ChatGPT was used as an AI coding assistant during the development of this project.

Its assistance included:

- Architecture and implementation guidance.
- Code debugging and error investigation.
- Test-case development and validation.
- Documentation preparation.
- Explanations of agent workflows and integrations.

The project developer directed the development process, reviewed code changes, configured integrations, executed the application, and validated the workflow.

AI assistance was used as a development aid, with project execution and testing used to verify the implementation.

---

## 👨‍💻 19. Conclusion

The Clinical Trial Literature Screener demonstrates how multiple AI agents, retrieval-augmented generation, vector search, critical evaluation, and human approval can be integrated into a single clinical literature screening workflow.

The project emphasizes modular architecture, structured outputs, evidence traceability, failure handling, and human oversight.

It provides a foundation for further research and development in AI-assisted clinical literature review.

---

<p align="center">

**Built with Python, LangGraph, Groq, FAISS, and AI-assisted development.**

*Clinical Trial Literature Screener — Working Research Prototype*

</p>
