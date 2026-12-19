
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

load_dotenv()

# 1. Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Connect ChromaDB
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# 3. Connect Groq
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# 4. Workflow State
class ReviewState(TypedDict):
    question: str
    research: str
    approved: bool
    answer: str


# 5. Research Node
def research_node(state: ReviewState):

    docs = retriever.invoke(state["question"])

    research = "\n\n".join(
        doc.page_content for doc in docs
    )

    return {"research": research}


# 6. Human Approval Node
def human_review_node(state: ReviewState):

    decision = interrupt({
        "question": state["question"],
        "research": state["research"],
        "message": "Approve this research?"
    })

    return {"approved": decision["approved"]}


# 7. Writer Node
def writer_node(state: ReviewState):

    prompt = ChatPromptTemplate.from_template("""
    Answer the question using this research:

    Research:
    {research}

    Question:
    {question}
    """)

    messages = prompt.invoke({
        "research": state["research"],
        "question": state["question"]
    })

    response = llm.invoke(messages)

    return {"answer": response.content}


# 8. Rejection Node
def rejection_node(state: ReviewState):

    return {
        "answer": "Human reviewer rejected this research."
    }


# 9. Conditional Routing
def check_approval(state: ReviewState):

    if state["approved"]:
        return "writer"

    return "rejected"


# 10. Build Workflow
workflow = StateGraph(ReviewState)

workflow.add_node("research", research_node)
workflow.add_node("human_review", human_review_node)
workflow.add_node("writer", writer_node)
workflow.add_node("rejected", rejection_node)

workflow.add_edge(START, "research")
workflow.add_edge("research", "human_review")

workflow.add_conditional_edges(
    "human_review",
    check_approval,
    {
        "writer": "writer",
        "rejected": "rejected"
    }
)

workflow.add_edge("writer", END)
workflow.add_edge("rejected", END)

# 11. Add Memory Checkpointer
memory = InMemorySaver()

app = workflow.compile(checkpointer=memory)


# 12. Terminal
print("Human-in-the-Loop Assistant Started!")
print("Type exit to stop.")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    config = {
        "configurable": {
            "thread_id": "review-session"
        }
    }

    result = app.invoke(
        {
            "question": question,
            "research": "",
            "approved": False,
            "answer": ""
        },
        config=config
    )

    if "__interrupt__" in result:

        review = result["__interrupt__"][0].value

        print("\nResearch Found:")
        print(review["research"])

        approval = input(
            "\nApprove? (yes/no): "
        ).strip().lower()

        result = app.invoke(
            Command(
                resume={"approved": approval == "yes"}
            ),
            config=config
        )

    print("\nAssistant:", result["answer"])
