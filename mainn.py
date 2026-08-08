from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from ddgs import DDGS

import numexpr



# =========================
# 1. Connect Ollama
# =========================

model = ChatOllama(
    model="mistral"
)



# =========================
# 2. Calculator Tool
# =========================

@tool
def calculator(expression: str) -> str:
    """
    Calculate mathematical expressions.
    Example:
    sqrt(144)
    10*5
    """

    try:
        result = numexpr.evaluate(expression)
        return str(result)

    except Exception as e:
        return f"Error: {e}"



# =========================
# 3. Web Search Tool
# =========================

@tool
def web_search(query: str) -> str:
    """
    Search the internet for information.
    """

    output = []

    with DDGS() as search:

        results = search.text(
            query,
            max_results=3
        )

        for r in results:
            output.append(
                r["body"]
            )


    return "\n".join(output)



# =========================
# 4. Create Agent
# =========================

agent = create_agent(
    model=model,
    tools=[
        calculator,
        web_search
    ],

    system_prompt=
    """
    You are a helpful AI assistant.
    Use calculator for math questions.
    Use web search for current information.
    """
)



# =========================
# 5. Ask Question
# =========================

if __name__ == "__main__":


    response = agent.invoke(
        {
            "messages":
            [
                {
                    "role": "user",
                    "content":
                    "What is the square root of 144 and who invented the transformer model?"
                }
            ]
        }
    )


    print(
        response["messages"][-1].content
    )