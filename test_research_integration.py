from literature.research_interface import get_research_evidence


def generate_hypothesis_input(research_question):

    print("\nConnecting to Literature Research Module...")

    research_data = get_research_evidence(

        query=research_question,

        top_k=5

    )

    print("\nResearch evidence received successfully!")

    print(
        "Research Question:",
        research_data["research_query"]
    )

    print(
        "Total Evidence:",
        research_data["total_results"]
    )

    validation = research_data["validation"]

    print(
        "\nEvidence Validation:",
        validation["valid"]
    )

    if not validation["valid"]:

        print("Warning: Some evidence records are invalid.")

        for error in validation["errors"]:

            print(error)

    print("\nEvidence for Hypothesis Generation Agent:")

    for item in research_data["research_evidence"]:

        print("\nPaper ID:", item["paper_id"])

        print("Chunk ID:", item["chunk_id"])

        print("Chunk Number:", item["chunk_number"])

        print("Source:", item["source_file"])

        print(
            "Research Content:",
            item["research_content"][:250]
        )

    return research_data


if __name__ == "__main__":

    question = "What are the challenges of machine learning?"

    evidence = generate_hypothesis_input(question)

    print("\nIntegration Test Completed!")

    print(
        "Valid Evidence:",
        evidence["validation"]["valid"]
    )