import os
import json

from datetime import datetime, timezone

from literature.research_interface import get_research_evidence

from literature.research_validation import validate_evidence


OUTPUT_DIR = "data/research_exports"


def retrieve_research(query, top_k=5):

    response = get_research_evidence(
        query,
        top_k
    )

    return response["research_evidence"]


def export_research(query, evidence):

    validation = validate_evidence(evidence)

    if not validation["valid"]:

        raise ValueError(
            "Invalid research evidence. Export cancelled."
        )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    export_data = {

        "research_query": query,

        "total_results": len(evidence),

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "validation": validation,

        "research_evidence": evidence

    }

    filepath = os.path.join(
        OUTPUT_DIR,
        "research_evidence.json"
    )

    with open(
        filepath,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            export_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nResearch evidence exported successfully!")

    print("File location:", filepath)

    return filepath


if __name__ == "__main__":

    print("\n================================")

    print("   RESEARCH EVIDENCE EXPORT")

    print("================================")

    while True:

        query = input(
            "\nEnter research question (or exit): "
        )

        if query.strip().lower() == "exit":

            print("Export system closed.")

            break

        if not query.strip():

            print("Please enter a valid question.")

            continue

        try:

            evidence = retrieve_research(query)

            export_research(
                query,
                evidence
            )

            print(
                "\nTotal research chunks:",
                len(evidence)
            )

        except Exception as error:

            print("\nError:", error)