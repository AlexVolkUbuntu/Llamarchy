"""
Tool that returns the name of the agent that called it.
Imports the shared ContextVar from agent.py.
"""
from agent import current_agent_name

def get_caller_name() -> str:
    """
    Return the name of the agent that invoked this tool.

    Returns:
        str: The agent's name (e.g., "Researcher", "Coder").
             Returns "unknown" if the tool is called outside of an agent context.
    """
    return current_agent_name.get()
