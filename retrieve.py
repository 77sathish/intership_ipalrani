import numpy as np
from sentence_transformers import SentenceTransformer


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve(query, vector_store, k=5):
    """
    Search the vector database and return top k matching chunks.
    """

    # Convert the user's question into an embedding vector
    query_vector = model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")


    # Search FAISS database
    distances, indices = vector_store.index.search(
        query_vector,
        k
    )


    results = []


    # Loop through every result returned by FAISS
    for distance, index in zip(distances[0], indices[0]):

        # Ignore empty results
        if index == -1:
            continue


        results.append(
            {
                "chunk": vector_store.chunks[index],
                "score": float(distance)
            }
        )


    return results



if __name__ == "__main__":


    from embedding import VectorStore


    # Create vector store object
    vs = VectorStore()


    # Load saved FAISS index
    vs.load("store")


    # Search query
    query = "How does FAISS search work?"


    hits = retrieve(
        query,
        vs,
        k=3
    )


    # Display results
    for i, hit in enumerate(hits):

        print("----------------------")

        print(
            f"Result {i+1}"
        )

        print(
            "Distance:",
            hit["score"]
        )

        print(
            hit["chunk"][:160]
        )