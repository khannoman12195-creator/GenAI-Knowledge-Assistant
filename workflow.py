
from typing import TypedDict, Literal

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from langgraph.graph.message import RemoveMessage

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

from config import get_llm
from vectorstore import get_retriever


# ==========================================
# 1. INITIALIZE COMPONENTS
# ==========================================

llm = get_llm()
retriever = get_retriever()


# ==========================================
# 2. DEFINE STATE
# ==========================================

class AssistantState(MessagesState):
    question: str
    route: str
    context: str
    answer: str
    approved: bool
    summary: str


# ==========================================
# 3. SUMMARIZE OLD CONVERSATION
# ==========================================

def summarize_conversation(state: AssistantState) -> dict:

    messages = state["messages"]

    # Keep the latest 6 messages
    old_messages = messages[:-6]
    recent_messages = messages[-6:]

    if len(old_messages) < 2:
        return {}

    old_conversation = "\n".join(
        f"{message.type}: {message.content}"
        for message in old_messages
    )

    previous_summary = state.get("summary", "")

    prompt = f"""
    Update the conversation summary.

    Previous summary:
    {previous_summary}

    Older conversation:
    {old_conversation}

    Keep important facts, user preferences,
    names and previous decisions.

    Write a concise summary.
    """

    response = llm.invoke(prompt)

    delete_messages = [
        RemoveMessage(id=message.id)
        for message in old_messages
    ]

    return {
        "summary": response.content,
        "messages": delete_messages
    }


# ==========================================
# 4. ROUTER
# ==========================================

def route_question(state: AssistantState) -> dict:

    prompt = f"""
    Decide whether this question requires searching
    project knowledge documents.

    Reply with only one word:
    SEARCH or DIRECT

    Question: {state['question']}
    """

    response = llm.invoke(prompt)
    decision = response.content.strip().upper()

    if decision == "SEARCH":
        return {"route": "search"}

    return {"route": "direct"}


# ==========================================
# 5. RETRIEVE KNOWLEDGE
# ==========================================

def retrieve_knowledge(state: AssistantState) -> dict:

    documents = retriever.invoke(state["question"])

    if not documents:
        context = "No relevant information found."
    else:
        context = "\n\n".join(
            doc.page_content for doc in documents
        )

    return {"context": context}


# ==========================================
# 6. HUMAN REVIEW
# ==========================================

def human_review(state: AssistantState) -> dict:

    decision = interrupt({
        "message": "Review retrieved information",
        "question": state["question"],
        "context": state["context"]
    })

    return {
        "approved": decision.get("approved", False)
    }


def approval_route(
    state: AssistantState
) -> Literal["approved", "rejected"]:

    return "approved" if state["approved"] else "rejected"


# ==========================================
# 7. BUILD CONVERSATION HISTORY
# ==========================================

def get_history(state: AssistantState) -> str:

    history = "\n".join(
        f"{message.type}: {message.content}"
        for message in state["messages"][:-1]
    )

    summary = state.get("summary", "")

    return f"""
    Previous conversation summary:
    {summary}

    Recent conversation:
    {history}
    """


# ==========================================
# 8. RAG ANSWER
# ==========================================

def generate_rag_answer(state: AssistantState) -> dict:

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful GenAI Knowledge Assistant.

    Use only the provided context for knowledge questions.
    If the information is unavailable, say you don't know.

    Conversation:
    {history}

    Context:
    {context}

    Question:
    {question}
    """)

    messages = prompt.invoke({
        "history": get_history(state),
        "context": state["context"],
        "question": state["question"]
    })

    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "messages": [AIMessage(content=response.content)]
    }


# ==========================================
# 9. DIRECT ANSWER
# ==========================================

def generate_direct_answer(state: AssistantState) -> dict:

    prompt = f"""
    You are a helpful GenAI Knowledge Assistant.

    {get_history(state)}

    User question:
    {state['question']}

    Answer clearly and naturally.
    """

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "messages": [AIMessage(content=response.content)]
    }


# ==========================================
# 10. REJECTION
# ==========================================

def reject_answer(state: AssistantState) -> dict:

    answer = "The retrieved information was not approved."

    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)]
    }


# ==========================================
# 11. BUILD LANGGRAPH
# ==========================================

builder = StateGraph(AssistantState)

builder.add_node("summarize", summarize_conversation)
builder.add_node("router", route_question)
builder.add_node("retrieve", retrieve_knowledge)
builder.add_node("human_review", human_review)
builder.add_node("rag_answer", generate_rag_answer)
builder.add_node("direct_answer", generate_direct_answer)
builder.add_node("reject", reject_answer