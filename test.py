from langchain_core.tools import tool


@tool
def calculator(expr: str) -> str:
    """
    This tool performs mathematical calculations.
    Input should be a valid mathematical expression.
    Example: 2+2 or 10*5
    """

    return str(eval(expr))


print(calculator.invoke("2+2"))