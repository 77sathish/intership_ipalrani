
import faiss


# =========================================================
# RETRIEVE FUNCTION
# =========================================================

def retrieve(query, vector_store, k=5):
    """
    Search the FAISS vector database and return
    the top k matching chunks.

    The same embedding model and normalization
    used by VectorStore are used here.
    """

    # -----------------------------------------------------
    # Step 1: Convert query into an embedding
    # -----------------------------------------------------

    query_vector = vector_store.model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")


    # -----------------------------------------------------
    # Step 2: Normalize query vector
    # -----------------------------------------------------
    # This is important because the documents were
    # normalized before being added to FAISS.

    faiss.normalize_L2(
        query_vector
    )


    # -----------------------------------------------------
    # Step 3: Make sure k is not too large
    # -----------------------------------------------------

    if vector_store.index.ntotal == 0:
        return []


    k = min(
        k,
        vector_store.index.ntotal
    )


    # -----------------------------------------------------
    # Step 4: Search FAISS
    # -----------------------------------------------------

    distances, indices = vector_store.index.search(
        query_vector,
        k
    )


    # -----------------------------------------------------
    # Step 5: Collect results
    # -----------------------------------------------------

    results = []


    for distance, index in zip(
        distances[0],
        indices[0]
    ):

        if index == -1:
            continue


        results.append(
            {
                "chunk": vector_store.chunks[index],
                "score": float(distance)
            }
        )


    return results


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    from embedding import VectorStore


    print("\n==============================")
    print("  FAISS Retrieval Test")
    print("==============================\n")


    # -----------------------------------------------------
    # Create vector store object
    # -----------------------------------------------------

    vs = VectorStore()


    # -----------------------------------------------------
    # Load saved FAISS database
    # -----------------------------------------------------

    vs.load(
        "store"
    )


    # -----------------------------------------------------
    # Search query
    # -----------------------------------------------------

    query = "How does FAISS search work?"


    print(
        "Query:",
        query
    )


    # -----------------------------------------------------
    # Retrieve top 3 chunks
    # -----------------------------------------------------

    hits = retrieve(
        query,
        vs,
        k=3
    )


    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    print(
        "\n=============================="
    )

    print(
        "Retrieved Results"
    )

    print(
        "=============================="
    )


    for i, hit in enumerate(
        hits,
        start=1
    ):

        print(
            "\n----------------------"
        )

        print(
            f"Result {i}"
        )

        print(
            "Similarity score:",
            hit["score"]
        )

        print(
            "Chunk:"
        )

        print(
            hit["chunk"][:500]
        )


    print(
        "\n=============================="
    )

    print(
        f"Total results: {len(hits)}"
    )

    print(
        "=============================="
    )
    
