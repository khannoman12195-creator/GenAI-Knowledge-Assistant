
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from typing_extensions import TypedDict

load_dotenv()

# 1. Connect Groq
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# 2. Define state
class ChatState(TypedDict):
    messages: list


# 3. Create chatbot node
def chatbot(state: ChatState):

    response = llm.invoke(state["messages"])

    return {
        "messages": [response]
    }


# 4. Build workflow
workflow = StateGraph(ChatState)

workflow.add_node("chatbot", chatbot)

workflow.add_edge(START, "chatbot")
workflow.add_edge("chatbot", END)

# 5. SQLite persistent memory
with SqliteSaver.from_conn_string(
    "conversation_history.db"
) as checkpointer:

    app = workflow.compile(
        checkpointer=checkpointer
    )

    # 6. Conversation identity
    config = {
        "configurable": {
            "thread_id": "noman-chat-1"
        }
    }

    # 7. Terminal chat
    print("Persistent Memory Chatbot Started!")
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

        print(
            "\nAssistant:",
            result["messages"][-1].content
        )
