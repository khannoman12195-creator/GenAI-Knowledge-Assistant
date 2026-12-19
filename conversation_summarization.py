
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    RemoveMessage
)

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES

load_dotenv()

# 1. Connect Groq
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# 2. Chatbot node
def chatbot(state: MessagesState):

    response = llm.invoke(state["messages"])

    return {"messages": [response]}


# 3. Check conversation length
def should_summarize(state: MessagesState):

    if len(state["messages"]) > 8:
        return "summarize"

    return "end"


# 4. Summarization node
def summarize_conversation(state: MessagesState):

    messages = state["messages"]

    # Keep the latest 4 messages
    old_messages = messages[:-4]
    recent_messages = messages[-4:]

    summary_prompt = [
        SystemMessage(
            content=(
                "Summarize this conversation. "
                "Preserve important facts, user preferences, "
                "questions and decisions."
            )
        )
    ] + old_messages

    summary_response = llm.invoke(summary_prompt)

    summary_message = SystemMessage(
        content="Previous conversation summary: "
        + summary_response.content
    )

    # Replace old messages with summary and recent messages
    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            summary_message,
            *recent_messages
        ]
    }


# 5. Build workflow
workflow = StateGraph(MessagesState)

workflow.add_node("chatbot", chatbot)
workflow.add_node("summarize", summarize_conversation)

workflow.add_edge(START, "chatbot")

workflow.add_conditional_edges(
    "chatbot",
    should_summarize,
    {
        "summarize": "summarize",
        "end": END
    }
)

workflow.add_edge("summarize", END)

# 6. Add memory
memory = InMemorySaver()

app = workflow.compile(
    checkpointer=memory
)

# 7. Conversation ID
config = {
    "configurable": {
        "thread_id": "summary-chat-1"
    }
}

# 8. Terminal chat
print("Conversation Summarization Assistant Started!")
print("Type exit to stop.")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    result = app.invoke(
        {
            "messages": [
                HumanMessage(content=question)
            ]
        },
        config=config
    )

    print("\nAssistant:", result["messages"][-1].content)
