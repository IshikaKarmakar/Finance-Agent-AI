import os
from typing import Optional

from langchain_google_genai import ChatGoogleGenerativeAI

# Safe imports for different LangChain versions
try:
    from langchain.agents import AgentExecutor, create_tool_calling_agent
except ImportError:
    try:
        from langchain.agents.agent import AgentExecutor
        from langchain.agents.tool_calling_agent.base import create_tool_calling_agent
    except ImportError:
        from langchain_classic.agents import (
            AgentExecutor,
            create_tool_calling_agent,
        )

from tools import ALL_TOOLS
from prompt import get_agent_prompt


def initialize_finance_agent(
    api_key: Optional[str] = None,
    model_name: str = "gemini-3.6-flash",
    temperature: float = 0.0,
    verbose: bool = True,
) -> AgentExecutor:
    """
    Initialize the Finance AI Agent.
    """

    effective_api_key = api_key or os.environ.get("GOOGLE_API_KEY")

    if not effective_api_key:
        raise ValueError("Missing GOOGLE_API_KEY.")

    # Initialize Gemini
    llm = ChatGoogleGenerativeAI(
        google_api_key=effective_api_key,
        model=model_name,   # <-- Uses the model selected in Streamlit
        temperature=temperature,
    )

    # Prompt
    prompt = get_agent_prompt()

    # Agent
    agent = create_tool_calling_agent(
        llm=llm,
        tools=ALL_TOOLS,
        prompt=prompt,
    )

    # Executor
    return AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=verbose,
        handle_parsing_errors=True,
    )