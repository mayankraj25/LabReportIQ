from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
import os
from dotenv import load_dotenv
load_dotenv()

CHROMA_DIR="vectorstore/chroma_store"

def build_vector_db():
    loader=TextLoader("data/lab_guidelines.txt")
    docs=loader.load()
    text_splitter=CharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    chunks=text_splitter.split_documents(docs)
    embeddings=HuggingFaceEmbeddings(model_name=os.getenv("EMBEDDING_MODEL"))
    db=Chroma.from_documents(chunks,embeddings,collection_name="lab_guidelines",persist_directory=CHROMA_DIR)

def get_context(query):
    embedding=HuggingFaceEmbeddings(model_name=os.getenv("EMBEDDING_MODEL"))
    db=Chroma(persist_directory=CHROMA_DIR,embedding_function=embedding)
    results=db.similarity_search(query,k=5)
    return [docs.page_content for docs in results]


if __name__ == "__main__":
    build_vector_db()