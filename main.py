import time
from typing import TypedDict

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from config import get_llm
from vectorstore import get_retriever


# ==========================================
# 1. INITIALIZE PROJECT COMPONENTS
# ==========================================

llm = get_llm()
retriever = get_retriever()

conversation_summary = ""


# ==========================================
# 2. RAG KNOWLEDGE SEARCH TOOL
# ==========================================

@tool
def search_knowledge(query: str) -> str:
    """Search project knowledge documents using RAG."""

    documents = retriever.invoke(query)

    if not documents:
        return "No relevant information found."

    return "\n\n".join(
        document.page_content for document in documents
    )


# ==========================================
# 3. MULTI-AGENT WORKFLOW
# ==========================================

class ResearchState(TypedDict):
    question: str
    context: str
    answer: str


def researcher(state: ResearchState):
    documents = retriever.invoke(state["question"])

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    return {"context": context}


def writer(state: ResearchState):
    prompt = ChatPromptTemplate.from_template("""
    You are a professional research writer.

    Answer the question using the research context.
    If the context is insufficient, clearly mention it.

    Research Context:
    {context}

    Question:
    {question}
    """)

    messages = prompt.invoke({
        "context": state["context"],
        "question": state["question"]
    })

    response = llm.invoke(messages)

    return {"answer": response.content}


builder = StateGraph(ResearchState)

builder.add_node("researcher", researcher)
builder.add_node("writer", writer)

builder.add_edge(START, "researcher")
builder.add_edge("researcher", "writer")
builder.add_edge("writer", END)

research_graph = builder.compile()


# ==========================================
# 4. MULTI-AGENT TOOL WITH HUMAN APPROVAL
# ==========================================

@tool
def multi_agent_research(question: str) -> str:
    """Run a detailed research workflow using multiple agents."""

    approval = input(
        "\nHuman Approval Required: Allow multi-agent research? (yes/no): "
    )

    if approval.lower().strip() not in ["yes", "y"]:
        return "Research cancelled by user."

    result = research_graph.invoke({
        "question": question,
        "context": "",
        "answer": ""
    })

    return result["answer"]


# ==========================================
# 5. CONVERSATION SUMMARIZATION
# ==========================================

def summarize_conversation(messages):
    prompt = ChatPromptTemplate.from_template("""
    Summarize this conversation.

    Preserve:
    - Important facts
    - User preferences
    - Questions and answers
    - Important project details

    Conversation:
    {conversation}

    Write a concise summary.
    """)

    conversation = "\n".join(
        f"{type(message).__name__}: {message.content}"
        for message in messages
        if isinstance(message.content, str)
    )

    response = llm.invoke(
        prompt.invoke({"conversation": conversation})
    )

    return response.content


# ==========================================
# 6. CREATE MAIN AI AGENT
# ==========================================

SYSTEM_PROMPT = """
You are a professional GenAI Knowledge Assistant.

Rules:
1. Answer general questions directly.
2. Use search_knowledge for project knowledge questions.
3. Use multi_agent_research for detailed research requests.
4. Never invent information from knowledge documents.
5. Use the conversation history and summary when relevant.
6. Give clear and useful answers.
"""


# ==========================================
# 7. TERMINAL APPLICATION
# ==========================================

def main():

    global conversation_summary

    with SqliteSaver.from_conn_string(
        "conversation_history.db"
    ) as checkpointer:

        agent = create_agent(
            model=llm,
            tools=[
                search_knowledge,
                multi_agent_research
            ],
            system_prompt=SYSTEM_PROMPT,
            checkpointer=checkpointer
        )

        config = {
            "configurable": {
                "thread_id": "noman-main-assistant"
            }
        }

        print("\n===================================")
        print("  GENAI KNOWLEDGE ASSISTANT")
        print("===================================")
        print("RAG: Enabled")
        print("Multi-Agent: Enabled")
        print("Human Approval: Enabled")
        print("SQLite Memory: Enabled")
        print("Summarization: Enabled")
        print("\nCommands: exit | reset | summary")

        while True:

            question = input("\nYou: ").strip()

            if not question:
                continue

            if question.lower() == "exit":
                print("\nAssistant: Goodbye!")
                break

            if question.lower() == "reset":
                config["configurable"]["thread_id"] = (
                    "noman-session-" + str(time.time_ns())
                )
                conversation_summary = ""
                print("New conversation started.")
                continue

            if question.lower() == "summary":
                state = agent.get_state(config)
                messages = state.values.get("messages", [])

                if messages:
                    conversation_summary = summarize_conversation(
                        messages
                    )
                    print("\nConversation Summary:")
                    print(conversation_summary)
                else:
                    print("No conversation history available.")

                continue

            try:
                user_message = question

                if conversation_summary:
                    user_message = (
                        "Previous conversation summary:\n"
                        + conversation_summary
                        + "\n\nCurrent question:\n"
                        + question
                    )

                result = agent.invoke(
                    {
                        "messages": [
                            HumanMessage(content=user_message)
                        ]
                    },
                    config=config
                )

                answer = result["messages"][-1].content

                print("\nAssistant:", answer)

            except Exception as error:
                print("\nError:", error)


if __name__ == "__main__":
    main()
