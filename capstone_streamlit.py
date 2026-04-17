import streamlit as st
from agent import run_agent

#init
if "state" not in st.session_state:
    st.session_state.state = {
        "messages": [],
        "eval_retries": 0
    }

st.title("Agentic AI Course Assistant")

# input
user_input = st.text_input("Ask your question:")

if st.button("Send"):
    result = run_agent(user_input, st.session_state.state)
    st.session_state.state = result

# display chat
for msg in st.session_state.state["messages"]:
    st.write(msg)

# reset
if st.button("New Conversation"):
    st.session_state.state = {
        "messages": [],
        "eval_retries": 0
    }