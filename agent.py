import os
from typing import Optional
from langchain_openai import ChatOpenAI

# Safe multi-version agent imports
try:
    from langchain.agents import AgentExecutor, create_tool_calling_agent
except ImportError:
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

from tools import ALL_TOOLS
from prompt import get_agent_prompt


def initialize_finance_agent(
    api_key: Optional[str] = None,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    verbose: bool = True
) -> AgentExecutor:
    """
    Initializes and returns a LangChain AgentExecutor equipped with
    custom personal finance tools and structured prompts.
    """
    effective_api_key = api_key or os.environ.get("OPENAI_API_KEY")
    
    if not effective_api_key:
        raise ValueError("Missing OpenAI API Key. Provide it via parameter or OPENAI_API_KEY environment variable.")

    # 1. Initialize the LLM
    llm = ChatOpenAI(
        api_key=effective_api_key,
        model=model_name,
        temperature=temperature
    )

    # 2. Get the structured chat prompt
    prompt = get_agent_prompt()

    # 3. Create the LangChain Tool-Calling Agent
    agent = create_tool_calling_agent(
        llm=llm,
        tools=ALL_TOOLS,
        prompt=prompt
    )

    # 4. Construct and return the Executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=verbose,
        handle_parsing_errors=True
    )

    return agent_executor