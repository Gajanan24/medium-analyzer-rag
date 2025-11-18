from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import os


load_dotenv()

if __name__ == "__main__":
    print("Loading document...")
    loader = TextLoader("blog.txt",  encoding="utf-8")
    documents = loader.load()

    print("Splitting document into chunks...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0) 
    docs = text_splitter.split_documents(documents)
    print(f"Number of chunks created: {len(docs)}")

    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))


    vector_store = PineconeVectorStore.from_documents(docs,embeddings, index_name=os.getenv("INDEX_NAME"))


    print("Document ingestion completed.")

   




