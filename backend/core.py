from dotenv import load_dotenv
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from constnts import INDEX_NAME
load_dotenv()

def run_llm(user_query: str) -> str:
    # create embeddings
    # define LLM
    # define template
    #  define the vector index
    # create a retreival chain, create a stuff document chain

    chat = ChatOpenAI(
        temperature=0,
        verbose=True,
        model_name="gpt-3.5-turbo",
    )
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    docsearch = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)

    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    stuff_documents_chain = create_stuff_documents_chain(chat, retrieval_qa_chat_prompt)

    qa = create_retrieval_chain(
        retriever=stuff_documents_chain, combine_docs_chain=stuff_documents_chain
    )
    result = qa.invoke(input={"input": user_query})
    return result


if __name__ == "__main__":
    run_llm("Tell me about a bad prompt in Requirement Gathering phase")
