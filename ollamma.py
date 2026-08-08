from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="mistral")

response = llm.invoke("What is 2+2?")

print(response)