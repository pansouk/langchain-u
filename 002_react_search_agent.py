import os
from typing import Any, List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch

load_dotenv()


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="The agent's answer to query")
    sources: List[Source] = Field(
        default_factory=list,
        description="List of sources used to generate the answer",
    )


llm = ChatAnthropic(model_name=os.getenv("MODEL_NAME", "claude-opus-4-6"))  # type: ignore
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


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
