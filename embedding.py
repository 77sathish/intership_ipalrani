
import faiss
import pickle
from sentence_transformers import SentenceTransformer


# ==========================================
# Embedding Model
# ==========================================

MODEL_NAME = "all-MiniLM-L6-v2"


class VectorStore:

    def __init__(self):
        """
        Initialize the embedding model and FAISS index.
        """

        print("Loading embedding model...")

        self.model = SentenceTransformer(MODEL_NAME)

        # all-MiniLM-L6-v2 produces 384-dimensional vectors
        self.dimension = 384

        # FAISS Inner Product index
        # After normalization, Inner Product = Cosine Similarity
        self.index = faiss.IndexFlatIP(
            self.dimension
        )

        # Store original text chunks
        self.chunks = []

        print("Embedding model loaded.")
        print("FAISS vector store initialized.")


    # ==========================================
    # Add Documents
    # ==========================================

    def add_chunks(self, chunks):
        """
        Convert text chunks into embeddings
        and store them in FAISS.
        """

        if not chunks:
            print("No chunks to add.")
            return


        print(
            f"Creating embeddings for {len(chunks)} chunks..."
        )


        # Convert text into embeddings
        embeddings = self.model.encode(
            chunks,
            convert_to_numpy=True
        )


        # FAISS requires float32
        embeddings = embeddings.astype(
            "float32"
        )


        # Normalize vectors
        # This allows Inner Product to behave
        # like cosine similarity
        faiss.normalize_L2(
            embeddings
        )


        # Add vectors to FAISS
        self.index.add(
            embeddings
        )


        # Store original text
        self.chunks.extend(
            chunks
        )


        print(
            f"Added {len(chunks)} chunks."
        )

        print(
            f"Total vectors in FAISS: "
            f"{self.index.ntotal}"
        )


    # ==========================================
    # Search
    # ==========================================

    def search(self, query, k=3):
        """
        Search for the most relevant chunks
        for a user's question.
        """

        # If vector store is empty
        if self.index.ntotal == 0:
            return []


        # Make sure k does not exceed
        # the number of stored vectors
        k = min(
            k,
            self.index.ntotal
        )


        # Convert user query into embedding
        query_vector = self.model.encode(
            [query],
            convert_to_numpy=True
        )


        # FAISS requires float32
        query_vector = query_vector.astype(
            "float32"
        )


        # Normalize query vector
        faiss.normalize_L2(
            query_vector
        )


        # Search FAISS
        distances, indices = self.index.search(
            query_vector,
            k
        )


        results = []


        # Get matching text chunks
        for idx in indices[0]:

            if idx != -1:

                results.append(
                    self.chunks[idx]
                )


        return results


    # ==========================================
    # Save Vector Store
    # ==========================================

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


        print(
            "Vector store saved successfully."
        )

        print(
            f"FAISS index: {path}.faiss"
        )

        print(
            f"Text chunks: {path}.pkl"
        )


    # ==========================================
    # Load Vector Store
    # ==========================================

    def load(self, path="store"):
        """
        Load an existing FAISS index
        and its text chunks.
        """

        self.index = faiss.read_index(
            path + ".faiss"
        )


        with open(
            path + ".pkl",
            "rb"
        ) as f:

            self.chunks = pickle.load(
                f
            )


        print(
            "Vector store loaded successfully."
        )

        print(
            f"Total vectors: "
            f"{self.index.ntotal}"
        )

        print(
            f"Total chunks: "
            f"{len(self.chunks)}"
        )
```
