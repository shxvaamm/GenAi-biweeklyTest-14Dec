import argparse
import json
from pathlib import Path

from ingest import ingest_pdf
from rag import answer

ASSESSMENT_QUESTIONS = [
    {
        "id": "Q1",
        "question": (
            "What is the cliff period and total vesting schedule for Employee Stock "
            "Ownership Plans (ESOPs) granted to Band-3 engineers?"
        ),
    },
    {
        "id": "Q2",
        "question": "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    },
    {
        "id": "Q3",
        "question": (
            "What is the maximum daily hotel-lodging reimbursement limit, in USD, for "
            "employee business travel to Tier-1 international cities?"
        ),
    },
    {
        "id": "Q4",
        "question": (
            "How many weeks of paid paternity leave are full-time employees entitled to, "
            "and within what period after the child's birth must the leave be taken?"
        ),
    },
    {
        "id": "Q5",
        "question": "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
    },
]

OUTPUTS_DIR = Path("outputs")


def run_assessment() -> list[dict]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    print("\n=== Running NovaPay HR Policy Assessment Questions ===\n")
    for item in ASSESSMENT_QUESTIONS:
        qid = item["id"]
        question = item["question"]
        res = answer(question)
        entry = {
            "id": qid,
            "question": question,
            "answer": res["answer"],
            "sources": res["sources"],
        }
        results.append(entry)

        print(f"{qid}: {question}")
        print(f"Answer : {res['answer']}")
        print(f"Sources: {res['sources']}\n")

    json_path = OUTPUTS_DIR / "results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_lines = ["# NovaPay HR Policy Assistant — Assessment Results\n"]
    for entry in results:
        sources_str = ", ".join(entry["sources"]) if entry["sources"] else "None"
        md_lines.append(f"## {entry['id']}. {entry['question']}\n")
        md_lines.append(f"- **Answer:** {entry['answer']}")
        md_lines.append(f"- **Sources:** {sources_str}\n")

    md_path = OUTPUTS_DIR / "results.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Saved results to {json_path} and {md_path}.")
    return results


def main():
    parser = argparse.ArgumentParser(description="NovaPay HR Policy Assistant")
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        default=None,
        help="Ask a custom HR policy question instead of running the 5 assessment questions.",
    )
    args = parser.parse_args()

    # Load existing ChromaDB without re-embedding (ingests only if empty)
    ingest_pdf(rebuild=False)

    if args.question:
        res = answer(args.question)
        print(f"\nQuestion: {args.question}")
        print(f"Answer  : {res['answer']}")
        print(f"Sources : {res['sources']}")
    else:
        run_assessment()


if __name__ == "__main__":
    main()
