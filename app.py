import streamlit as st
from Scout_step5 import create_chat_history, ask_scout

company_logo = "images/the_keepsake.svg"
scout_icon = "images/scout_icon.svg"

AVATARS = {
    "user": "🤔",
    "assistant": scout_icon,
}

st.set_page_config(page_title="Scout - Keepsake Analyst", page_icon=scout_icon)
#st.title("Scout")
st.image(company_logo)
st.caption("Business Analyst at the Keepsake")

# Streamlit reruns this whole script on every interaction,
# so the chat history must live in session_state to persist
if "chat_history" not in st.session_state:
    st.session_state.chat_history = create_chat_history()

# sidebar button to wipe memory and start over
with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.chat_history = create_chat_history()
        st.rerun()

# display previous messages (skip the system prompt)
for message in st.session_state.chat_history:
    if message["role"] != "system":
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            st.markdown(message["content"])

# chat input replaces the while loop + input() from the terminal version
user_prompt = st.chat_input("Ask Scout a question...")

if user_prompt:
    # add and show the user's message
    st.session_state.chat_history.append({"role": "user", "content": user_prompt})
    with st.chat_message("user", avatar = "🤔"):
        st.markdown(user_prompt)

    # get and show the agent's reply
    with st.chat_message("assistant", avatar= scout_icon):
        with st.spinner("Scout is thinking..."):
            reply = ask_scout(st.session_state.chat_history, user_prompt)
        st.markdown(reply)

    # add the reply to short-term memory
    st.session_state.chat_history.append({"role": "assistant", "content": reply})