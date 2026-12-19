
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from config import get_llm
from vectorstore import get_retriever


# ==========================================
# 1. INITIALIZE COMPONENTS
# ==========================================

llm = get_llm()
retriever = get_retriever()


# ==========================================
# 2. DEFINE SHARED STATE
# ==========================================

class MultiAgentState(TypedDict):
    question: str
    research: str
    final_answer: str


# ==========================================
# 3. RESEARCHER AGENT
# ==========================================

def researcher_agent(state: MultiAgentState) -> dict:

    print("\n[Researcher Agent] Researching...")

    documents = retriever.invoke(state["question"])

    if not documents:
        research = "No relevant information found in knowledge base."
    else:
        research = "\n\n".join(
            doc.page_content for doc in documents
        )

    print("[Researcher Agent] Research completed.")

    return {
        "research": research
    }


# ==========================================
# 4. WRITER AGENT
# ==========================================

def writer_agent(state: MultiAgentState) -> dict:

    print("\n[Writer Agent] Preparing final answer...")

    prompt = f"""
    You are a professional AI Writer.

    A Researcher Agent has collected the following information:

    RESEARCH:
    {state['research']}

    USER QUESTION:
    {state['question']}

    Instructions:
    1. Use the research to answer the question.
    2. Do not invent facts from the research.
    3. If research is insufficient, clearly mention it.
    4. Explain the answer in simple language.
    """

    response = llm.invoke(prompt)

    print("[Writer Agent] Answer completed.")

    return {
        "final_answer": response.content
    }


# ==========================================
# 5. BUILD MULTI-AGENT GRAPH
# ==========================================

builder = StateGraph(MultiAgentState)

builder.add_node("researcher", researcher_agent)
builder.add_node("writer", writer_agent)

builder.add_edge(START, "researcher")
builder.add_edge("researcher", "writer")
builder.add_edge("writer", END)


# ==========================================
# 6. COMPILE GRAPH
# ==========================================

multi_agent_graph = builder.compile()


# ==========================================
# 7. TERMINAL APPLICATION
# ==========================================

def main():

    print("\n================================")
    print(" GENAI MULTI-AGENT ASSISTANT")
    print("================================")
    print("Researcher Agent: Ready")
    print("Writer Agent: Ready")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Assistant: Goodbye!")
            break

        if not question:
            continue

        result = multi_agent_graph.invoke({
            "question": question,
            "research": "",
            "final_answer": ""
        })

        print("\nAssistant:", result["final_answer"])


if __name__ == "__main__":
    main()
