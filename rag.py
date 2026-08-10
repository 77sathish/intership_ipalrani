
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

from embedding import VectorStore


# =========================================================
# 1. Load LLM
# =========================================================

print("\n==============================")
print("  RAG Knowledge Assistant")
print("==============================\n")

print("Loading Mistral model...")

llm = OllamaLLM(
    model="mistral"
)

print("Mistral model loaded.")


# =========================================================
# 2. Load FAISS vector database
# =========================================================

print("\nLoading FAISS vector database...")

vs = VectorStore()

vs.load(
    "store"
)

print("FAISS database ready.")


# =========================================================
# 3. RAG Prompt
# =========================================================

RAG_PROMPT = PromptTemplate(

    input_variables=[
        "context",
        "question"
    ],

    template="""
You are a helpful assistant.

Answer ONLY using the context below.

If the context does not contain the answer,
say "I don't know."

Context:

{context}

Question:

{question}

Answer:
"""
)


# =========================================================
# 4. RAG Function
# =========================================================

def rag_answer(question):

    print("\nSearching the vector database...")

    # -----------------------------------------------------
    # Step 1: Retrieve relevant documents from FAISS
    # -----------------------------------------------------

    documents = vs.search(
        question,
        k=2
    )


    # -----------------------------------------------------
    # Step 2: Check whether documents were found
    # -----------------------------------------------------

    if not documents:

        return {
            "answer": "I don't know.",
            "sources": []
        }


    print(
        f"Retrieved {len(documents)} relevant chunks."
    )


    # -----------------------------------------------------
    # Step 3: Convert documents into context
    # -----------------------------------------------------

    context = "\n\n".join(
        documents
    )


    # -----------------------------------------------------
    # Step 4: Limit context size
    # -----------------------------------------------------
    # This prevents sending an unnecessarily large
    # prompt to the local Mistral model.

    context = context[:6000]


    # -----------------------------------------------------
    # Step 5: Create final RAG prompt
    # -----------------------------------------------------

    prompt = RAG_PROMPT.format(

        context=context,

        question=question

    )


    print("\nSending question to Mistral...")


    # -----------------------------------------------------
    # Step 6: Send prompt to Mistral
    # -----------------------------------------------------

    try:

        response = llm.invoke(
            prompt
        )

    except Exception as e:

        print("\nERROR: Ollama could not generate a response.")

        print(
            "Details:",
            str(e)
        )

        return {

            "answer":
                "The RAG search worked, but Ollama/Mistral "
                "could not generate the answer.",

            "sources": documents

        }


    # -----------------------------------------------------
    # Step 7: Return answer + sources
    # -----------------------------------------------------

    return {

        "answer": response,

        "sources": documents

    }


# =========================================================
# 5. Run RAG Test
# =========================================================

if __name__ == "__main__":

    question = (
        "What is retrieval augmented generation?"
    )


    print("\n==============================")

    print("Question:")

    print(question)

    print("==============================")


    result = rag_answer(
        question
    )


    # -----------------------------------------------------
    # Display answer
    # -----------------------------------------------------

    print("\nAnswer:")

    print(
        result["answer"]
    )


    # -----------------------------------------------------
    # Display sources
    # -----------------------------------------------------

    print("\nSources:")


    if result["sources"]:

        for i, source in enumerate(
            result["sources"],
            start=1
        ):

            print(
                f"\n--- Source {i} ---"
            )

            print(
                source[:500]
            )

    else:

        print(
            "No sources found."
        )

