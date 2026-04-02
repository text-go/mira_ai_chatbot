import os
import json 
import sqlite3
import time

from typing import List, TypedDict

from dotenv import load_dotenv
load_dotenv()

# ================== LLM ==================
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

llm = ChatMistralAI(model="mistral-small-latest", max_tokens=800,temperature=0.7)


# ================== TOOLS ==================
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

search_tool = DuckDuckGoSearchRun()

MEMORY_JSON_PATH = "long_term_memory.json"
MEMORY_FAISS_PATH = "long_term_memory_faiss"

def load_memory():
    if not os.path.exists(MEMORY_JSON_PATH):
        return {"profile": {}, "goals": [], "preferences": []}
    with open(MEMORY_JSON_PATH, encoding="utf-8") as f:
        return json.load(f)

def save_memory(data):
    with open(MEMORY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def update_memory(text):
    mem = load_memory()
    t = text.lower()

    if "my name is" in t:
        mem["profile"]["name"] = text.split("is")[-1].strip()

    if "i want to" in t:
        mem["goals"].append(text)

    if "i like" in t:
        mem["preferences"].append(text)

    save_memory(mem)

def memory_context():
    return str(load_memory())

@tool
def analyze_pdf(file_path: str, query: str = "") -> str:
    """Analyze PDF and summarize content relevant to a query"""
    try:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        split = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = split.split_documents(docs)
        content = "\n\n".join(d.page_content for d in chunks)

        prompt = ChatPromptTemplate.from_template(
            """Analyze the following content:
{content}

User query: {query}

If the content is relevant to the query, answer it. Otherwise say the content is not relevant to the question."""
        )
        return (prompt | llm | StrOutputParser()).invoke({
            "content": content,
            "query": query
        })

    except Exception as e:
        return f"Error: {str(e)}"

@tool
def summarize_text(text: str) -> str:
    """Summarize text"""
    prompt = ChatPromptTemplate.from_template("Summarize:\n{text}")
    return (prompt | llm | StrOutputParser()).invoke({"text": text})

@tool
def calculator(a: float, b: float, operation: str) -> str:
    """Basic calculator"""
    try:
        if operation == "add":
            return str(a + b)
        elif operation == "sub":
            return str(a - b)
        elif operation == "mul":
            return str(a * b)
        elif operation == "div":
            return str(a / b if b != 0 else "Division by zero")
        return "Invalid operation"
    except Exception as e:
        return str(e)

@tool
def generate_code(description: str, language: str = "python") -> str:
    """Generate code based on a description and programming language"""
    prompt = ChatPromptTemplate.from_template(
        """You are an expert programmer. Generate clean, well-commented {language} code for the following task:

{description}

Return only the code with brief inline comments. Do not include any explanation outside the code."""
    )
    return (prompt | llm | StrOutputParser()).invoke({
        "description": description,
        "language": language
    })

@tool
def debug_code(error: str) -> str:
    """Explain and fix code errors"""
    return f"Analyze and fix this error:\n{error}"

def thinking(q):
    thoughts = ["🧠 Understanding task..."]

    if "weather" in q:
        thoughts.append("🌤️ Use weather API")
    if "news" in q:
        thoughts.append("📰 Fetch news")
    if "email" in q:
        thoughts.append("📧 Send email")
    if "open" in q:
        thoughts.append("💻 Open app")

    thoughts.append("🧩 Planning execution...")
    return "\n".join(thoughts)

@tool
def web_loader(url: str) -> str:
    """Load and extract text content from a web URL"""
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()
        return "\n\n".join([d.page_content for d in docs])
    except Exception as e:
        return f"Error loading URL: {str(e)}"

import requests


          


tools = [
    search_tool, analyze_pdf, summarize_text, calculator,
    generate_code, web_loader, debug_code
]
llm_with_tools = llm.bind_tools(tools)


def _tool_by_name(name: str):
    for t in tools:
        if getattr(t, "name", None) == name:
            return t
    return None

# ================== EMBEDDINGS ==================
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ================== SESSION DB ==================
from langchain_community.chat_message_histories import SQLChatMessageHistory

def get_session_history(session_id: str):
    return SQLChatMessageHistory(
        session_id=session_id,
        connection_string="sqlite:///chat_sessions.db"
    )

# ================== STATE ==================
class AgentState(TypedDict):
    question: str
    history: List[AIMessage]
    context: str
    persona: str

# ================== PERSONAS ==================
PERSONAS = {
    "teacher": "Explain simply with examples.",
    "planner": "Give structured step-by-step plans.",
    "partner": "Collaborative thinking.",
    "funny": "Be witty and humorous.",
    "strict": "Be concise and direct.",
    "motivator": "Encourage and inspire."
}

def detect_persona(question, selected=None):
    if selected:
        return selected

    q = question.lower()
    if "plan" in q:
        return "planner"
    elif "explain" in q:
        return "teacher"
    elif "joke" in q:
        return "funny"
    elif "motivate" in q:
        return "motivator"

    return "partner"

LEARN_FILE = "learning.json"

def load_learning():
    if not os.path.exists(LEARN_FILE):
        return []
    with open(LEARN_FILE, encoding="utf-8") as f:
        return json.load(f)

def save_learning(data):
    with open(LEARN_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def get_learned(q):
    for item in load_learning():
        if q.lower() in item["q"].lower():
            return item["a"]
    return None

def store_feedback(q, wrong, correct):
    data = load_learning()
    data.append({"q": q, "wrong": wrong, "a": correct})
    save_learning(data)


# ================== HYBRID RAG ==================
def get_context(query):
    context_parts = []

    if os.path.exists(MEMORY_FAISS_PATH):
        db = FAISS.load_local(MEMORY_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
        docs = db.similarity_search(query, k=2)
        context_parts += [d.page_content for d in docs]

    try:
        web = search_tool.run(query)
        context_parts.append(web)
    except:
        pass

    return "\n\n".join(context_parts)

# ================== MEMORY FILTER ==================
def is_important(text: str) -> bool:
    keywords = ["name", "goal", "project", "important", "remember", "preference"]
    return any(k in text.lower() for k in keywords)


def _assistant_has_content_or_tools(msg: AIMessage) -> bool:
    tc = getattr(msg, "tool_calls", None)
    if tc:
        return True
    c = msg.content
    if c is None:
        return False
    if isinstance(c, str):
        return bool(c.strip())
    if isinstance(c, list):
        return len(c) > 0
    return bool(c)


def _ensure_mistral_valid_assistant(msg: AIMessage) -> AIMessage:
    if _assistant_has_content_or_tools(msg):
        return msg
    try:
        return msg.model_copy(update={"content": " "})
    except AttributeError:
        return AIMessage(content=" ", tool_calls=getattr(msg, "tool_calls", None))


def _messages_safe_for_mistral(messages):
    return [
        _ensure_mistral_valid_assistant(m) if isinstance(m, AIMessage) else m
        for m in messages
    ]


# ================== NODES ==================
def assistant_node(state: AgentState):
    question = state["question"]
    history = state.get("history", [])

    persona_type = detect_persona(question, state.get("persona"))
    persona_instruction = PERSONAS[persona_type]

    context = get_context(question)

    system_message = SystemMessage(
        content=f"{persona_instruction}\nUse context:\n{context}"
    )

    messages = _messages_safe_for_mistral(
        [system_message] + history + [HumanMessage(content=question)]
    )
    response = llm_with_tools.invoke(messages)
    response = _ensure_mistral_valid_assistant(response)

    return {
        "history": history + [response],
        "context": context
    }

# ================== TOOL NODE ==================
def tool_node(state: AgentState):
    last_msg = state["history"][-1]

    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        tool_messages = []
        for call in last_msg.tool_calls:
            t = _tool_by_name(call["name"])
            if not t:
                continue
            result = t.invoke(call["args"])
            tid = call.get("id") or ""
            tool_messages.append(ToolMessage(content=str(result), tool_call_id=tid))

        return {"history": state["history"] + tool_messages}

    return state

# ================== MEMORY SAVE ==================
def save_memory_node(state: AgentState):
    if not state.get("history"):
        return {}

    text = f"Q: {state['question']} A: {state['history'][-1].content}"

    if not is_important(text):
        return {}

    new_doc = Document(page_content=text)

    if os.path.exists(MEMORY_FAISS_PATH):
        db = FAISS.load_local(MEMORY_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
        db.add_documents([new_doc])
    else:
        db = FAISS.from_documents([new_doc], embeddings)

    db.save_local(MEMORY_FAISS_PATH)
    return {}


def execute(step, retries=3):
    err = ""
    for i in range(retries):
        try:
            res = llm.bind_tools(tools).invoke(
                [HumanMessage(content=step + "\nError:" + err)]
            )

            if hasattr(res, "tool_calls") and res.tool_calls:
                outputs = []
                for call in res.tool_calls:
                    t = _tool_by_name(call["name"])
                    if not t:
                        continue
                    out = t.invoke(call["args"])
                    if "error" in str(out).lower():
                        raise Exception(out)
                    outputs.append(out)
                return "\n".join(outputs)

            return res.content

        except Exception as e:
            err = str(e)
            print("Retrying...", err)
            time.sleep(1)

    return f"Failed: {err}"


# ================== GRAPH ==================
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

checkpointer = SqliteSaver(
    sqlite3.connect("memory.sqlite", check_same_thread=False)
)

graph = StateGraph(AgentState)

graph.add_node("assistant", assistant_node)
graph.add_node("tools", tool_node)
graph.add_node("memory", save_memory_node)

graph.set_entry_point("assistant")

def route(state):
    last = state["history"][-1]
    # If the LLM wants to call a tool, go to the tools node
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    # Otherwise, proceed to save memory
    return "memory"

# Define the flow
graph.add_conditional_edges(
    "assistant", 
    route,
    {
        "tools": "tools",
        "memory": "memory"
    }
)

# After tools are run, go back to assistant to summarize/respond
graph.add_edge("tools", "assistant") 

# After memory is saved, end the conversation
graph.add_edge("memory", END)

app = graph.compile(checkpointer=checkpointer)


def run_agent(goal):
    print("\n🎯 Goal:", goal)

    plan_response = llm.invoke([
        HumanMessage(content=f"Break this goal into up to 5 clear, actionable steps. Return only a numbered list, one step per line.\nGoal: {goal}")
    ])
    lines = plan_response.content.strip().split("\n")
    steps = [line.lstrip("0123456789.). ").strip() for line in lines if line.strip()]

    for i, step in enumerate(steps[:5]):
        print(f"\n🧩 Step {i+1}: {step}")
        res = execute(step)
        print("✅", res)


# ================== MAIN LOOP ==================
if __name__ == "__main__":
    while True:
        q = input("\nYou: ")

        if q in ["exit", "quit"]:
            break

        learned = get_learned(q)
        if learned:
            print("AI:", learned)
            continue

        if "do this task" in q.lower():
            run_agent(q)
            continue

        print("\n", thinking(q))

        res = app.invoke(
            {"question": f"{memory_context()}\n{q}"},
            config={"configurable": {"thread_id": "main"}},
        )

        last = res["history"][-1]
        ai_reply = getattr(last, "content", None) or ""
        print("AI:", ai_reply)

        update_memory(q)