
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain.agents.middleware import before_model, after_agent
from langgraph.checkpoint.memory import InMemorySaver

from config import get_llm
from vectorstore import get_retriever


# ==========================================
# 1. INITIALIZE COMPONENTS
# ==========================================

llm = get_llm()
retriever = get_retriever()


# ==========================================
# 2. KNOWLEDGE SEARCH TOOL
# ==========================================

@tool
def search_knowledge(query: str) -> str:
    """Search project knowledge documents."""

    documents = retriever.invoke(query)

    if not documents:
        return "No relevant information found."

    return "\n\n".join(
        doc.page_content for doc in documents
    )


# ==========================================
# 3. BEFORE MODEL MIDDLEWARE
# ==========================================

@before_model
def log_before_model(state, runtime):

    print("\n[MIDDLEWARE] Model is about to execute.")

    print(
        "[MIDDLEWARE] Messages:",
        len(state["messages"])
    )

    return None


# ==========================================
# 4. AFTER AGENT MIDDLEWARE
# ==========================================

@after_agent
def log_after_agent(state, runtime):

    print("\n[MIDDLEWARE] Agent execution completed.")

    if state["messages"]:
        print(
            "[MIDDLEWARE] Last message:",
            state["messages"][-1].content[:150]
        )

    return None


# ==========================================
# 5. CREATE MEMORY
# ==========================================

memory = InMemorySaver()


# ==========================================
# 6. CREATE AGENT WITH MIDDLEWARE
# ==========================================

agent = create_agent(
    model=llm,
    tools=[search_knowledge],
    system_prompt=(
        "You are a helpful GenAI Knowledge Assistant. "
        "Use search_knowledge for project-related questions. "
        "Answer general questions directly."
    ),
    middleware=[
        log_before_model,
        log_after_agent
    ],
    checkpointer=memory
)


# ==========================================
# 7. TERMINAL APPLICATION
# ==========================================

def main():

    config = {
        "configurable": {
            "thread_id": "middleware-session"
        }
    }

    print("\nGENAI KNOWLEDGE ASSISTANT")
    print("Middleware Logging Enabled")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Assistant: Goodbye!")
            break

        if not question:
            continue

        result = agent.invoke(
            {
                "messages": [
                    {"role": "user", "content": question}
                ]
            },
            config=config
        )

        print(
            "\nAssistant:",
            result["messages"][-1].content
        )


if __name__ == "__main__":
    main()
