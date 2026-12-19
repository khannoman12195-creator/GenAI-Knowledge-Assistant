
from langchain_core.prompts import ChatPromptTemplate

from config import get_llm
from vectorstore import get_retriever


# Initialize components
llm = get_llm()
retriever = get_retriever()


# Retrieve relevant knowledge
def retrieve_context(question: str) -> str:

    documents = retriever.invoke(question)

    if not documents:
        return "No relevant information found."

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    return context


# Generate answer using retrieved knowledge
def answer_question(question: str) -> str:

    context = retrieve_context(question)

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful GenAI Knowledge Assistant.

    Answer the question using only the provided context.

    Context:
    {context}

    Question:
    {question}

    If the answer is not available in the context,
    clearly say that you don't know.
    """)

    messages = prompt.invoke({
        "context": context,
        "question": question
    })

    response = llm.invoke(messages)

    return response.content
