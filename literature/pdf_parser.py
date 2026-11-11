import os
import pymupdf

# Folder containing downloaded PDF files
PDF_DIR = "data/papers"

# Folder where extracted text will be stored
OUTPUT_DIR = "data/extracted_text"

# Create output directory if it does not exist
os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_text(pdf_path):
    """
    Extract text from every page of a PDF.
    """

    document = pymupdf.open(pdf_path)
    extracted_text = ""

    try:
        for page_number, page in enumerate(document, start=1):

            page_text = page.get_text()

            extracted_text += f"\n\n--- Page {page_number} ---\n"
            extracted_text += page_text

    finally:
        document.close()

    return extracted_text


def process_pdfs():

    print("\n======================================")
    print("   RESEARCH PAPER PDF TEXT EXTRACTOR")
    print("======================================\n")

    # Check whether PDF directory exists
    if not os.path.exists(PDF_DIR):
        print("PDF folder not found!")
        print("Please download research papers first.")
        return

    # Get all PDF files
    pdf_files = [
        filename
        for filename in os.listdir(PDF_DIR)
        if filename.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print("No PDF files found in data/papers.")
        return

    print(f"Total PDF files found: {len(pdf_files)}\n")

    successful = 0
    failed = 0

    for index, filename in enumerate(pdf_files, start=1):

        pdf_path = os.path.join(PDF_DIR, filename)

        print(f"\n[{index}/{len(pdf_files)}] Processing: {filename}")

        try:

            # Extract PDF text
            text = extract_text(pdf_path)

            # Check whether text was extracted
            if not text.strip():
                print("Warning: No readable text found.")
                failed += 1
                continue

            # Create output text filename
            output_filename = os.path.splitext(filename)[0] + ".txt"

            output_path = os.path.join(
                OUTPUT_DIR,
                output_filename
            )

            # Save extracted text
            with open(output_path, "w", encoding="utf-8") as file:
                file.write(text)

            print("Status: Successfully extracted")
            print(f"Characters extracted: {len(text)}")
            print(f"Saved to: {output_path}")

            successful += 1

        except Exception as error:

            print("Status: Extraction failed")
            print(f"Error: {error}")

            failed += 1

    # Final report
    print("\n======================================")
    print("          EXTRACTION SUMMARY")
    print("======================================")

    print(f"Total PDFs: {len(pdf_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    print("\nExtracted text location:")
    print(OUTPUT_DIR)

    print("\nPDF text extraction completed!")


if __name__ == "__main__":
    process_pdfs()