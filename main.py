import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI , OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from langchain_classic import hub

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

load_dotenv()

if __name__ == "__main__":
    print("Loading document...")

    embeddings = OpenAIEmbeddings()
    llm = ChatOpenAI()
    query = "what is Pinecone in machine learning?"
    # chain = PromptTemplate.from_template(template=query) | llm
    # result = chain.invoke(input={})

    # print("Result:", result.content)

    vector_store = PineconeVectorStore(
        index_name=os.getenv("INDEX_NAME"),
        embedding=embeddings
    )

    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")

    combine_docs_chain = create_stuff_documents_chain(llm=llm, prompt=retrieval_qa_chat_prompt) 

    retrival_chain = create_retrieval_chain(
        retriever=vector_store.as_retriever(),
        combine_docs_chain=combine_docs_chain
    )

    result = retrival_chain.invoke(input={"input": query})


    print(result)


        
  
