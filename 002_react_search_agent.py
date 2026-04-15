import os
from typing import Any
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch

load_dotenv()


llm = ChatAnthropic(model_name=os.getenv("MODEL_NAME", "claude-opus-4-6"))  # type: ignore
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    print("React Search Agent")
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Find 3-5 jobs in Athens Greece for Software Team Lead or AI Engineer?"
                )
            ]
        }
    )
    print(result)


if __name__ == "__main__":
    main()
