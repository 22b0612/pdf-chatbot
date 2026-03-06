# re (regular expressions) is used to detect patterns in text
# Here it helps identify section headers inside the document
import re


def extract_headers(docs):

    # List to store detected document section headers
    headers = []

    # Regex pattern to detect headings like:
    # "1 Introduction", "3.2 Attention", "7 Conclusion"
    pattern = r"^\d+(\.\d+)*\s+[A-Z][A-Za-z\s\-]+"

    # Iterate through all document chunks
    for doc in docs:

        # Split chunk text into individual lines
        lines = doc.page_content.split("\n")

        for line in lines:

            # Remove leading/trailing whitespace
            line = line.strip()

            # If a line matches the header pattern, store it
            if re.match(pattern, line):
                headers.append(line)

    # Remove duplicate headers and return the list
    return list(set(headers))