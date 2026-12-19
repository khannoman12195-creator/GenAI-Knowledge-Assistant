
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

load_dotenv()

# 1. Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Vector Database
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# 3. LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# 4. Workflow State
class AgentState(TypedDict):
    question: str
    route: str
    context: str
    answer: str


# 5. Decide route
def decide_route(state: AgentState):

    question = state["question"]

    prompt = f"""
    Decide whether the question needs knowledge base search.

    If it asks about Python, GenAI, RAG, LangChain,
    or technical knowledge, return: search

    For greetings or general conversation, return: direct

    Return only one word: search or direct.

    Question: {question}
    """

    response = llm.invoke(prompt)
    route = response.content.strip().lower()

    if "search" in route:
        route = "search"
    else:
        route = "direct"

    return {"route": route}


# 6. Search Node
def search_node(state: AgentState):

    docs = retriever.invoke(state["question"])

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    return {"context": context}


# 7. Generate answer from context
def rag_answer_node(state: AgentState):

    prompt = ChatPromptTemplate.from_template("""
    Answer using only this context:

    {context}

    Question: {question}
    """)

    messages = prompt.invoke({
        "context": state["context"],
        "question": state["question"]
    })

    response = llm.invoke(messages)

    return {"answer": response.content}


# 8. Direct answer node
def direct_answer_node(state: AgentState):

    response = llm.invoke(state["question"])

    return {"answer": response.content}


# 9. Conditional function
def route_question(state: AgentState):

    if state["route"] == "search":
        return "search"

    return "direct"


# 10. Build graph
workflow = StateGraph(AgentState)

workflow.add_node("decide", decide_route)
workflow.add_node("search", search_node)
workflow.add_node("rag_answer", rag_answer_node)
workflow.add_node("direct", direct_answer_node)

workflow.add_edge(START, "decide")

workflow.add_conditional_edges(
    "decide",
    route_question,
    {
        "search": "search",
        "direct": "direct"
    }
)

workflow.add_edge("search", "rag_answer")
workflow.add_edge("rag_answer", END)
workflow.add_edge("direct", END)

app = workflow.compile()


# 11. Terminal
print("Conditional GenAI Assistant Started!")
print("Type exit to stop.")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    result = app.invoke({
        "question": question,
        "route": "",
        "context": "",
        "answer": ""
    })

    print("\nAssistant:", result["answer"])
    print("Selected route:", result["route"])
