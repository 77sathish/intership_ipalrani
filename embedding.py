import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

# Import functions from chunking.py
from chunking import load_text, chunk_text


MODEL_NAME = "all-MiniLM-L6-v2"


class VectorStore:

    def __init__(self):
        """
        Initialize embedding model and FAISS index.
        """

        self.model = SentenceTransformer(MODEL_NAME)

        # MiniLM produces 384-dimensional vectors
        self.dimension = 384

        # FAISS index for cosine similarity
        self.index = faiss.IndexFlatIP(self.dimension)

        # Store original text chunks
        self.chunks = []


    def add_chunks(self, chunks):
        """
        Convert text chunks into embeddings
        and store them in FAISS.
        """

        if not chunks:
            return


        # Convert text -> vectors
        embeddings = self.model.encode(
            chunks,
            convert_to_numpy=True
        )


        # FAISS requires float32
        embeddings = embeddings.astype("float32")


        # Normalize vectors
        faiss.normalize_L2(embeddings)


        # Add vectors into index
        self.index.add(embeddings)


        # Save original text
        self.chunks.extend(chunks)


        print(
            f"Added {len(chunks)} chunks. "
            f"Total vectors: {self.index.ntotal}"
        )


    def search(self, query, k=2):
        """
        Find most similar chunks.
        """

        query_vector = self.model.encode(
            [query],
            convert_to_numpy=True
        )


        query_vector = query_vector.astype("float32")


        faiss.normalize_L2(query_vector)


        distances, indices = self.index.search(
            query_vector,
            k
        )


        results = []

        for idx in indices[0]:

            if idx != -1:
                results.append(self.chunks[idx])


        return results


    def save(self, path="store"):
        """
        Save FAISS index and text chunks.
        """

        faiss.write_index(
            self.index,
            path + ".faiss"
        )


        with open(
            path + ".pkl",
            "wb"
        ) as f:

            pickle.dump(
                self.chunks,
                f
            )


    def load(self, path="store"):
        """
        Load FAISS index and chunks.
        """

        self.index = faiss.read_index(
            path + ".faiss"
        )


        with open(
            path + ".pkl",
            "rb"
        ) as f:

            self.chunks = pickle.load(f)


# =========================================================
# MAIN PROGRAM
# =========================================================

if __name__ == "__main__":

    print("\n==============================")
    print("  AI Knowledge Assistant")
    print("  Embedding + FAISS Test")
    print("==============================\n")


    # -----------------------------------------------------
    # STEP 1: Load document
    # -----------------------------------------------------

    document_text = load_text(
        "C:\\Users\\kanth\\Desktop\\Moral Stories.pdf"
    )


    print(
        f"Document loaded successfully."
    )

    print(
        f"Total characters: {len(document_text)}"
    )


    # -----------------------------------------------------
    # STEP 2: Create chunks
    # -----------------------------------------------------

    document_chunks = chunk_text(
        document_text
    )


    print(
        f"Total chunks created: "
        f"{len(document_chunks)}"
    )


    # -----------------------------------------------------
    # STEP 3: Create vector store
    # -----------------------------------------------------

    vs = VectorStore()


    print(
        "\nEmbedding model loaded."
    )


    # -----------------------------------------------------
    # STEP 4: Convert chunks into embeddings
    #         and store them in FAISS
    # -----------------------------------------------------

    vs.add_chunks(
        document_chunks
    )


    # -----------------------------------------------------
    # STEP 5: Test semantic search
    # -----------------------------------------------------

    query = "What is the moral of the story?"


    print(
        f"\nSearch Query:"
    )

    print(
        query
    )


    answer = vs.search(
        query,
        k=2
    )


    # -----------------------------------------------------
    # STEP 6: Display retrieved chunks
    # -----------------------------------------------------

    print(
        "\n=============================="
    )

    print(
        "Retrieved Chunks"
    )

    print(
        "=============================="
    )


    for i, chunk in enumerate(
        answer,
        start=1
    ):

        print(
            f"\n--- Chunk {i} ---"
        )

        print(
            chunk[:500]
        )


    # -----------------------------------------------------
    # STEP 7: Save FAISS vector store
    # -----------------------------------------------------

    vs.save(
        "store"
    )


    print(
        "\n=============================="
    )

    print(
        "Vector store saved successfully."
    )

    print(
        "Files created:"
    )

    print(
        "store.faiss"
    )

    print(
        "store.pkl"
    )

    print(
        "==============================\n"
    )