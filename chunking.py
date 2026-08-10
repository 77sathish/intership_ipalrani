
from pathlib import Path


def load_text(
    file_path=r"C:\Users\kanth\Desktop\Hands-On-Machine-Learning-with-Scikit-Learn-and-TensorFlow.pdf"
):
    """
    Load text from a .txt or .pdf file.

    Args:
        file_path (str): Path of the document

    Returns:
        str: Extracted text from the document
    """

    path = Path(file_path)

    # Check if file exists
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    # Handle PDF files
    if path.suffix.lower() == ".pdf":

        try:
            import fitz  # PyMuPDF

            document = fitz.open(path)

            text = ""

            for page in document:
                text += page.get_text()

            document.close()

            return text

        except ImportError:
            raise ImportError(
                "PyMuPDF is required. "
                "Install it using: pip install pymupdf"
            )

    # Handle normal text files
    elif path.suffix.lower() == ".txt":

        return path.read_text(
            encoding="utf-8"
        )

    else:
        raise ValueError(
            "Only .txt and .pdf files are supported"
        )


def chunk_text(
    text,
    chunk_size=500,
    overlap=100
):
    """
    Split text into overlapping chunks.

    Args:
        text (str): Text to split
        chunk_size (int): Number of words per chunk
        overlap (int): Words shared between chunks

    Returns:
        list: List of text chunks
    """

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = words[start:end]

        chunks.append(
            " ".join(chunk)
        )

        # Move forward but keep overlap
        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    # ==========================================
    # STEP 1: Load document
    # ==========================================

    document_text = load_text(
        r"C:\Users\kanth\Desktop\Hands-On-Machine-Learning-with-Scikit-Learn-and-TensorFlow.pdf"
    )

    print(
        "Document loaded successfully."
    )

    print(
        f"Total characters: {len(document_text)}"
    )


    # ==========================================
    # STEP 2: Create chunks
    # ==========================================

    document_chunks = chunk_text(
        document_text
    )


    # ==========================================
    # STEP 3: Show result
    # ==========================================

    print(
        f"Total chunks created: "
        f"{len(document_chunks)}"
    )


    print(
        "\nFirst chunk preview:"
    )


    if document_chunks:

        print(
            document_chunks[0][:200]
        )

    else:

        print(
            "No chunks were created."
        )

