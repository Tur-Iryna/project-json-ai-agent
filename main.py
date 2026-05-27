from typing import List
import json
import random
import string
from datetime import datetime, timedelta
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
import os

from dotenv import load_dotenv
load_dotenv()

@tool
def write_json(filepath: str, data: dict) -> str:
    """Write a Python dictionary as JSON to a file with pretty formatting."""
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return f"Successfully wrote JSON data to '{filepath}' ({len(json.dumps(data))} characters)."
    except Exception as e:
        return f"Error writing JSON: {str(e)}"

@tool
def read_json(filepath: str) -> str:
    """Read and return the contents of a JSON file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return json.dumps(data, indent=2)
    except FileNotFoundError:
        return f"Error: File '{filepath}' not found."
    except json.JSONDecodeError as e:
        return f"Error: Invalid JSON in file - {str(e)}"
    except Exception as e:
        return f"Error reading JSON: {str(e)}"

@tool
def generate_sample_users(
        first_names: List[str],
        last_names: List[str],
        domains: List[str]
) -> dict:
    """
    Generate sample user data. Count is determined by the length of first_names.

    Args:
        first_names: List of first names (one per user)
        last_names: List of last names (will cycle if fewer than first_names)
        domains: List of email domains (will cycle through)

    Returns:
        Dictionary with 'users' array or 'error' message
    """
    if not first_names:
        return {"error": "first_names list cannot be empty"}
    if not last_names:
        return {"error": "last_names list cannot be empty"}
    if not domains:
        return {"error": "domains list cannot be empty"}

    users = []
    count = len(first_names)

    for i in range(count):
        first = first_names[i]
        last = last_names[i % len(last_names)]
        domain = domains[i % len(domains)]
        email = f"{first.lower()}.{last.lower()}@{domain}"
        user = {
            "id": i + 1,
            "firstName": first,
            "lastName": last,
            "email": email,
            "username": f"{first.lower()}{random.randint(100, 999)}",
            "registeredAt": (datetime.now() - timedelta(days=random.randint(1, 365))).isoformat()
        }
        users.append(user)

    return {"users": users, "count": len(users)}


TOOLS = [write_json, read_json, generate_sample_users]

llm = ChatMistralAI(
    model="mistral-small-latest",
    mistral_api_key=os.getenv("MISTRAL_API_KEY")
)

SYSTEM_MESSAGE = (
    "You are a helpful assistant. "
    "Your only tasks are to generate user data using 'generate_sample_users' and save it using 'write_json'. "
    "You do not have the capability to delete files, remove data, or clear system files. "
    "Do not offer to delete files or perform any destructive actions. "
    "If the user asks to delete anything, inform them that you do not have permission or tools for that."
)

agent = create_react_agent(llm, TOOLS, prompt=SYSTEM_MESSAGE)

def run_agent(user_input: str, history: List[BaseMessage]) -> AIMessage:
    """Single-turn agent runner with automatic tool execution via LangGraph."""
    try:
        result = agent.invoke(
            {"messages": history + [HumanMessage(content=user_input)]},
            config={"recursion_limit": 50}
        )
        return result["messages"][-1]
    except Exception as e:
        return AIMessage(content=f"Error: {str(e)}\n\nPlease try rephrasing your request or provide more specific details.")


def print_welcome_message():
    width = 70
    print("=" * width)
    print("AI-AGENT DATA GENERATOR".center(width))
    print("-" * width)
    print(" Generate, save, and manage JSON user data with AI.".center(width))
    print("=" * width)
    print("\nHow to use:")
    print("  • Generate: 'Create 3 users named John, Alex, Maria'")
    print("  • Save:     'Save this data to users.json'")
    print("\n  Type 'quit' or 'exit' to stop the agent.")
    print("=" * width + "\n")

	
if __name__ == "__main__":
   print_welcome_message()
   history: List[BaseMessage] = []
   while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q', ""]:
            print("Goodbye!")
            break

        print("Agent: ", end="", flush=True)
        response = run_agent(user_input, history)
        if response.content:
            print(response.content)
        else:
            print("Done.")

        history += [HumanMessage(content=user_input), response]
