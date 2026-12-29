import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(override=True)

#step1 Building RAG Retriever

embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2" )

def build_retriver(pdf_path : str):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 800,
        chunk_overlap = 100
    )

    chunks = splitter.split_documents(document)

    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore.as_retriever(search_kwargs = {"k":4})

academic_retriever = build_retriver("academics_handbook.pdf")
fee_retriever = build_retriver("fee_structure.pdf")

#step2 - state

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

class State(TypedDict):
    programme : str # BCA, BBA, BCOM
    messages : Annotated[list, add_messages] # reducer used to avoid overwriting
    query_type : str #academic, fee
    retrieved_context : str #

""" How the annotated internally works
state["messages"] = add_messages(
    state["messages"],
    new_messages
)
"""

#step3 - Nodes geenration

#This is not a router node, this node is used id to update the query in the state and then 
# router decides which node to route actually

def classifier_node(state : State ) -> dict:
    """ Look at the latest user message and decide which path to take"""

    last_message = state['messages'][-1].content

    prompt = (
        "Classify the following student query into exactly one category: "
"'academic', 'fee', or 'general'.\n\n"
"Use 'academic' for questions about attendance, exams, grading, credits, "
"promotion, course structure, summer training, or degree requirements.\n"
"Use 'fee' for questions about tuition, payment, refund, late charges, "
"scholarships, or any money-related topic.\n"
"Use 'general' for greetings, casual talk, or anything not related to "
"the college rules or fee.\n\n"
f"Query: {last_message}\n\n"
"Return only one word: academic, fee, or general."
    )

    response = llm.invoke(prompt)
    category = response.text.strip().lower()

    if "academic" in category:
        category = "academic"
    elif "fee" in category:
        category = "fee"
    else:
        category = "general"

    return {"query_type" : category}


#academic node
def academic_rag_node(state: State) -> dict:
    """ Retrieves relevant chunks from the academics handboo."""
    query = state["messages"][-1].content
    docs = academic_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}

#fee node
def fee_rag_node(state: State) -> dict:
    """Retrieves relevant chunks from the fee structure PDF."""
    query = state["messages"][-1].content
    docs = fee_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}

#general query node
def general_node(state: State) ->dict:
    """Answers directly using the LLM' s own knowledge, no retrival needed."""
    return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}


#Final response node

def response_node(state: State)->dict:
    """Generates the final answer, personalized using the students programme"""
    query = state["messages"][-1].content
    programme = state.get("programme", "Unknown")
    context = state["retrieved_context"]

    if context == "NO_RETRIEVAL_NEEDED":
        prompt = (
        f"You are a friendly college assistant talking to a {programme} student. "
        f"Answer this question using your own general knowledge:\n\n{query}"
    )
    else:
        prompt = (
        f"You are a college assistant helping a {programme} student. "
        "Use the following context from the official college documents to answer "
        "the question accurately. If the context mentions specific figures for "
        "different programmes, highlight the one relevant to {programme} if poss"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Give a clear, friendly, and precise answer."
    )

    response = llm.invoke(prompt)
    return {"messages": [("ai", response.text.strip())]}

#step 4 - router function

def route_query(state:State) :
    if state['query_type'] == 'academic':
        return "academic_rag"
    elif state['query_type'] == 'fee':
        return "fee_rag"
    else:
        return "general"

#step 5 - Building the graph

graph = StateGraph(State)

graph.add_node("classifier", classifier_node)
graph.add_node("academic_rag", academic_rag_node)
graph.add_node("fee_rag", fee_rag_node)
graph.add_node("general", general_node)
graph.add_node("response", response_node)

#edges

graph.add_edge(START, "classifier")

graph.add_conditional_edges(
    "classifier",route_query
)

graph.add_edge("academic_rag", "response")
graph.add_edge("fee_rag", "response")
graph.add_edge("general", "response")

graph.add_edge("response", END)

app = graph.compile()

#step 6 - Run the code

print ("Welcome to the college assistant\n\n")

print( " which programme are you in ? \n\n")


print(" 1. BCA")
print(" 1. BBA")
print(" 1. BCOOM")

choice = input("\n Enter 1,2 or 3")

programme_map = {
    "1": "BCA",
    "2": "BBA",
    "3": "B.Com (H)"
}
student_programme = programme_map.get(choice, "BCA")

print(f"\nGreat! You're set as a {student_programme} student.")

while True:
    user_query = input("You: ")

    if user_query.lower() in ["exit", "quit"]:
        break

    result = app.invoke({
        "programme": student_programme,
        "messages": [("human", user_query)]
    })

    print(f"Assistant : {result['messages'][-1].content}")