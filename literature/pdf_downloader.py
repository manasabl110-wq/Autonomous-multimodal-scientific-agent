import os
import re
import requests

from arxiv_fetcher import fetch_research_papers

DOWNLOAD_DIR = "data/papers"

os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_papers(topic):
    papers = fetch_research_papers(topic)

    print(f"\nFound {len(papers)} research papers.")

    for index, paper in enumerate(papers, start=1):
        title = paper["title"]
        pdf_url = paper["pdf_url"]

        safe_title = re.sub(r'[^\w-]', '_', title)
        filename = f"{index}_{safe_title[:80]}.pdf"
        filepath = os.path.join(DOWNLOAD_DIR, filename)

        if os.path.exists(filepath):
            print(f"Already downloaded: {filename}")
            continue

        try:
            response = requests.get(pdf_url, timeout=60)
            response.raise_for_status()

            if not response.content.startswith(b"%PDF"):
                print(f"Invalid PDF: {title}")
                continue
            

            with open(filepath, "wb") as file:
                file.write(response.content)

            print(f"Downloaded successfully: {filename}")

        except requests.RequestException as error:
            print(f"Download failed: {title}")
            print("Error:", error)


if __name__ == "__main__":
    topic = input("Enter research topic: ")
    download_papers(topic)