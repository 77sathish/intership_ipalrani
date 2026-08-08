from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama

from embedding import VectorStore



# -----------------------------
# Load LLM
# -----------------------------

llm = Ollama(
    model="mistral"
)



# -----------------------------
# Load FAISS vector database
# -----------------------------

vs = VectorStore()

vs.load(
    "store"
)



# -----------------------------
# RAG prompt
# -----------------------------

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



# -----------------------------
# RAG Function
# -----------------------------


def rag_answer(question):


    # Step 1:
    # Retrieve documents from FAISS

    documents = vs.search(
        question,
        k=2
    )


    # Step 2:
    # Convert list into text

    context = "\n\n".join(
        documents
    )


    # Step 3:
    # Create final prompt

    prompt = RAG_PROMPT.format(

        context=context,

        question=question

    )


    # Step 4:
    # Send prompt to Mistral

    response = llm.invoke(
        prompt
    )


    # Step 5:
    # Return answer + sources

    return {

        "answer": response,

        "sources": documents

    }




# -----------------------------
# Run
# -----------------------------


if __name__ == "__main__":


    result = rag_answer(

        "What is retrieval augmented generation?"

    )


    print(
        "\nAnswer:"
    )

    print(
        result["answer"]
    )


    print(
        "\nSources:"
    )


    for source in result["sources"]:

        print(
            "-",
            source
        )