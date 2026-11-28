import streamlit as st
from src.rag_engine import ITSupportRAG

st.set_page_config(page_title="Enterprise IT Support Assistant",page_icon="🛠️")
st.title("🛠️ Enterprise IT Support Assistant")
st.caption("Research prototype | Fine-tuned LLM + retrieved knowledge | Not connected to production systems")

@st.cache_resource
def load_bot():
    return ITSupportRAG(use_adapter=True)

with st.sidebar:
    st.header("About this prototype")
    st.write("Answers are grounded in the bundled educational knowledge base. It cannot execute fixes or access company systems.")
    st.warning("Never enter passwords, tokens, MFA codes, personal data, or confidential incident details.")

if "messages" not in st.session_state: st.session_state.messages=[]
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]): st.markdown(msg["content"])

query=st.chat_input("Describe your IT issue (exclude secrets)...")
if query:
    st.session_state.messages.append({"role":"user","content":query})
    with st.chat_message("user"): st.markdown(query)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching knowledge and generating a grounded response..."):
                result=load_bot().answer(query)
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("Retrieved knowledge sources"):
                    for s in result["sources"]:
                        st.write(f"- **{s['id']} — {s['title']}** (similarity: {s['score']})")
            st.caption("Similarity scores are retrieval signals, not calibrated confidence or proof of correctness.")
            st.session_state.messages.append({"role":"assistant","content":result["answer"]})
        except Exception as e:
            st.error(f"Could not load the model or index: {e}")
