import streamlit as st
import uuid
import time
from chatbot import app, memory_context, get_learned, update_memory, thinking, run_agent, analyze_pdf

st.set_page_config(page_title="Mira AI Pro", layout="wide")

# ================= STYLE =================
st.markdown("""
<style>
body {background-color: #0e1117; color: white;}
.chat-box {padding: 12px; border-radius: 12px; margin-bottom: 10px;}
.user {background-color: #1f77b4;}
.ai {background-color: #2ca02c;}
.sidebar .sidebar-content {background-color: #111;}
</style>
""", unsafe_allow_html=True)

# ================= SESSION =================
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "chat" not in st.session_state:
    st.session_state.chat = []

# ================= SIDEBAR =================
st.sidebar.title("⚙️ Mira Controls")

persona = st.sidebar.selectbox(
    "Persona",
    ["auto", "teacher", "planner", "partner", "funny", "strict", "motivator"]
)

st.sidebar.markdown("---")

# File Upload
st.sidebar.markdown("### 📂 Upload PDF")
uploaded_file = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])

pdf_query = st.sidebar.text_input("Ask about PDF")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    if st.sidebar.button("Analyze PDF"):
        result = analyze_pdf.invoke({"file_path": "temp.pdf", "query": pdf_query})
        st.sidebar.success(result)

st.sidebar.markdown("---")

# Memory Viewer
if st.sidebar.checkbox("🧠 Show Memory"):
    st.sidebar.write(memory_context())

# Clear chat
if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.chat = []

# ================= MAIN =================
st.title("🤖 Mira AI Pro")

# Chat Display
for role, msg in st.session_state.chat:
    css = "user" if role == "user" else "ai"
    st.markdown(f'<div class="chat-box {css}"><b>{role.upper()}:</b> {msg}</div>', unsafe_allow_html=True)

# Input
user_input = st.text_input("💬 Type your message...")

col1, col2 = st.columns([1,1])

send = col1.button("Send")
auto_task = col2.button("⚡ Auto Task")

# ================= ACTION =================
if send and user_input:
    st.session_state.chat.append(("user", user_input))

    # learned
    learned = get_learned(user_input)
    if learned:
        st.session_state.chat.append(("ai", learned))
        st.rerun()

    # thinking
    thoughts = thinking(user_input)
    st.session_state.chat.append(("ai", thoughts))

    # streaming effect
    placeholder = st.empty()

    res = app.invoke(
        {"question": f"{memory_context()}\n{user_input}", "persona": None if persona == "auto" else persona},
        config={"configurable": {"thread_id": st.session_state.session_id}},
    )

    last = res["history"][-1]
    ai_reply = getattr(last, "content", "")

    streamed_text = ""
    for char in ai_reply:
        streamed_text += char
        placeholder.markdown(f"<div class='chat-box ai'><b>AI:</b> {streamed_text}</div>", unsafe_allow_html=True)
        time.sleep(0.01)

    st.session_state.chat.append(("ai", ai_reply))

    update_memory(user_input)

    st.rerun()

# ================= AUTO TASK =================
if auto_task and user_input:
    st.session_state.chat.append(("user", user_input))

    with st.spinner("Executing multi-step plan..."):
        run_agent(user_input)

    st.session_state.chat.append(("ai", "✅ Task executed. Check terminal logs."))
    st.rerun()

# ================= FOOTER =================
st.markdown("---")
st.caption("🚀 Mira AI Pro | Streaming + PDF + Memory + Auto Agent + Personas")
