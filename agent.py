# imports
from typing import TypedDict, List
from datetime import datetime
from sentence_transformers import SentenceTransformer
import chromadb
from langgraph.graph import StateGraph, END

# state
class State(TypedDict):
    question: str
    messages: List[str]
    route: str
    retrieved: str
    sources: list
    tool_result: str
    answer: str
    faithfulness: float
    eval_retries: int
    user_name: str

# embedding + db
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client()
collection = client.get_or_create_collection("course_kb")

docs = [
    "LangGraph is used to build stateful multi-step AI workflows using nodes and edges.",
    "ChromaDB is a vector database used for storing embeddings and retrieving relevant documents.",
    "RAG stands for Retrieval-Augmented Generation which combines retrieval and generation.",
    "Memory in AI systems allows storing conversation history for better context.",
    "StateGraph manages flow of data between nodes in an agent system.",
    "Evaluation nodes check whether answers are grounded in retrieved data.",
    "Tools are used when external information like time or calculations are needed.",
    "Streamlit is used to build web-based UI for AI applications.",
    "Embedding models convert text into vectors for similarity search.",
    "Faithfulness measures how well the answer is based on retrieved context."
]

existing = collection.get()

if len(existing["ids"]) == 0:
    for i, d in enumerate(docs):
        emb = model.encode(d).tolist()
        collection.add(
            documents=[d],
            embeddings=[emb],
            ids=[str(i)]
        )

# nodes

def memory_node(state):
    msgs = state.get("messages", [])
    msgs.append(state["question"])
    msgs = msgs[-6:]

    # extract name
    if "my name is" in state["question"].lower():
        name = state["question"].split("is")[-1].strip()
        return {"messages": msgs, "user_name": name}

    return {"messages": msgs}


def router_node(state):
    q = state["question"].lower()

    if "time" in q or "calculate" in q:
        return {"route": "tool"}
    
    return {"route": "retrieve"}


def retrieval_node(state):
    q_emb = model.encode(state["question"]).tolist()

    results = collection.query(query_embeddings=[q_emb], n_results=3)

    docs = results["documents"][0]

    context = ""
    for d in docs:
        context += "[Concept] " + d + "\n"

    return {"retrieved": context, "sources": ["kb"]}


def tool_node(state):
    return {"tool_result": str(datetime.now())}


def answer_node(state):
    if state.get("tool_result"):
        return {"answer": "Current time is " + state["tool_result"]}

    context = state.get("retrieved", "")

    if context:
        return {"answer": "Based on course material:\n" + context}

    return {"answer": "I don't know. Please refer to course material."}


def eval_node(state):
    if state.get("retrieved"):
        score = 1.0
    else:
        score = 0.5

    retries = state.get("eval_retries", 0)

    return {
        "faithfulness": score,
        "eval_retries": retries + 1
    }


def save_node(state):
    msgs = state.get("messages", [])
    msgs.append(state["answer"])
    return {"messages": msgs}


# routing

def route_decision(state):
    if state["route"] == "tool":
        return "tool"
    return "retrieve"


def eval_decision(state):
    if state["faithfulness"] < 0.7 and state["eval_retries"] < 2:
        return "answer"
    return "save"


# graph

graph = StateGraph(State)

graph.add_node("memory", memory_node)
graph.add_node("router", router_node)
graph.add_node("retrieve", retrieval_node)
graph.add_node("tool", tool_node)
graph.add_node("answer", answer_node)
graph.add_node("eval", eval_node)
graph.add_node("save", save_node)

graph.set_entry_point("memory")

graph.add_edge("memory", "router")

graph.add_conditional_edges(
    "router",
    route_decision,
    {
        "retrieve": "retrieve",
        "tool": "tool"
    }
)

graph.add_edge("retrieve", "answer")
graph.add_edge("tool", "answer")

graph.add_edge("answer", "eval")

graph.add_conditional_edges(
    "eval",
    eval_decision,
    {
        "answer": "answer",
        "save": "save"
    }
)

graph.add_edge("save", END)

app = graph.compile()


# run

def run_agent(question, state):
    state["question"] = question
    result = app.invoke(state)
    return result