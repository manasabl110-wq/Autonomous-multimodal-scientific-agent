import os
import re
import unicodedata

INPUT_DIR = "data/extracted_text"
OUTPUT_DIR = "data/cleaned_text"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def clean_text(text):

    # Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Remove invisible characters
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)

    # Remove null characters
    text = text.replace("\x00", "")

    # Fix words broken across lines
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    # Remove unnecessary spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def process_text_files():

    print("\n========== TEXT CLEANING SYSTEM ==========")

    if not os.path.exists(INPUT_DIR):
        print("Extracted text folder not found!")
        return

    files = [
        name for name in os.listdir(INPUT_DIR)
        if name.lower().endswith(".txt")
    ]

    if not files:
        print("No text files found!")
        return

    successful = 0
    failed = 0

    for index, filename in enumerate(files, start=1):

        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)

        try:
            with open(input_path, "r", encoding="utf-8") as file:
                original_text = file.read()

            cleaned_text = clean_text(original_text)

            if not cleaned_text:
                print(f"{filename}: Empty document")
                failed += 1
                continue

            with open(output_path, "w", encoding="utf-8") as file:
                file.write(cleaned_text)

            print(f"[{index}] Cleaned: {filename}")
            print("Original characters:", len(original_text))
            print("Cleaned characters:", len(cleaned_text))

            successful += 1

        except Exception as error:
            print(f"Error processing {filename}: {error}")
            failed += 1

    print("\n========== CLEANING SUMMARY ==========")
    print("Total files:", len(files))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    process_text_files()
