
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from config import get_llm
from vectorstore import get_retriever


# 1. Load existing project components
llm = get_llm()
retriever = get_retriever()


# 2. Create knowledge search tool
@tool
def search_knowledge(query: str) -> str:
    """Search project knowledge documents for relevant information."""

    documents = retriever.invoke(query)

    if not documents:
        return "No relevant information found."

    results = []

    for doc in documents:
        results.append(doc.page_content)

    return "\n\n".join(results)


# 3. Create conversation memory
memory = InMemorySaver()


# 4. Create AI Agent
agent = create_agent(
    model=llm,
    tools=[search_knowledge],
    system_prompt=(
        "You are a helpful GenAI Knowledge Assistant. "
        "Use the search_knowledge tool when questions require "
        "information from project knowledge documents. "
        "For general questions, answer directly. "
        "Use previous conversation messages when relevant."
    ),
    checkpointer=memory
)


# 5. Create conversation configuration
config = {
    "configurable": {
        "thread_id": "conversation-1"
    }
}


# 6. Terminal chat
print("GenAI Knowledge Assistant Started!")
print("Agent + Tool Calling + Memory Enabled!")
print("Type 'exit' to stop.")


while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    result = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config=config
    )

    print("\nAssistant:", result["messages"][-1].content)
