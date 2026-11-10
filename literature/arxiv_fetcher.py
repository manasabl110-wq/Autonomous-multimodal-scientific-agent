import arxiv


def fetch_research_papers(topic):

    client = arxiv.Client()

    search = arxiv.Search(
        query=topic,
        max_results=5,
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []

    for result in client.results(search):

        paper = {
            "title": result.title,
            "authors": [author.name for author in result.authors],
            "summary": result.summary,
            "published": str(result.published),
            "pdf_url": result.pdf_url
            
        }

        papers.append(paper)

    return papers


if __name__ == "__main__":

    topic = input("Enter research topic: ")

    papers = fetch_research_papers(topic)

    for i, paper in enumerate(papers, 1):

        print("\nPaper:", i)
        print("Title:", paper["title"])
        print("Authors:", paper["authors"])
        print("Published:", paper["published"])
        print("Summary:", paper["summary"][:300])
        print("PDF:", paper["pdf_url"])