
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embeddings import get_embeddings

DB_PATH = "./chroma_db"


def get_vectorstore():

    embeddings = get_embeddings()

    vectorstore = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    # Check whether knowledge documents are already stored
    if vectorstore._collection.count() == 0:

        loader = TextLoader("knowledge.txt", encoding="utf-8")
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_documents(documents)

        vectorstore.add_documents(chunks)

        print(f"Added {len(chunks)} document chunks to ChromaDB.")

    return vectorstore


def get_retriever():

    vectorstore = get_vectorstore()

    return vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )
