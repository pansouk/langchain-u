import os

# from _typeshed import OpenBinaryMode
from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = os.getenv("MODEL_NAME")


# --- Tools ---
@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog"""

    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {
        "laptop": 1299.00,
        "headphones": 149.95,
        "keyboard": 89.50,
    }
    return prices.get(product, 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount code to a price and return the final price
    Available discount tiers are: bronze (5%), silver (12%), gold (34%)
    """

    print(
        f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')"
    )
    discounts = {
        "bronze": 5,
        "silver": 12,
        "gold": 34,
    }
    discount = discounts.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# --- Agent Loop---
@traceable(name="Langchain Agent Loop")
def run_agent(question: str):
    tοols = [get_product_price, apply_discount]
    tools_dict = {tool.name: tool for tool in tοols}
    llm = init_chat_model(MODEL, temperature=0)
    llm_with_tools = llm.bind_tools(tοols)

    print(f"Question: {question}\n")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant for an e-commerce store. "
                "You have access to the product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES -- You MUST follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "2. You MUST call the get_product_price tool to look up the price of any product.\n"
                "3. You MUST call the apply_discount tool to apply any discount.\n"
                "returned by get_product_price - do NOT pass a made-up price to apply_discount.\n"
                "4. If the user does not specify a discount tier, do not assume one.\n"
                ""
            )
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration: {iteration} ---")
        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call - force one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f" [Tool Selected {tool_name} with args: {tool_args}]")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_to_use.invoke(tool_args)
        print(f"    [Tool result] {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )

    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!\n")
    result = run_agent("What is the price of a laptop with a gold discount?")
