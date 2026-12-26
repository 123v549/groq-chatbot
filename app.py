# import streamlit as st
# from ragas_evaluation.rag_pipeline import run_rag

# st.set_page_config(
#     page_title="Groq RAG Chatbot",
#     page_icon="🤖",
#     layout="centered"
# )

# st.title("🤖Groq RAG Chatbot")
# st.write("Ask questions and get answers from your knowledge base")
# question=st.text_input("Enter your question")
# if st.button("Ask"):
#     if question:
#         try:
#             with st.spinner("Generating answer..."):
#                 result=run_rag(question)
#             st.subheader("Answer")    
#             st.write(result["response"])
            
#             with st.expander("view Retreieved Context"):
#                 for context in result["retrieved_contexts"]:
#                     st.write(context)
#         except Exception as e :
#             st.error(f"Error:{e}")
#     else:
#         st.warning("Please enter a question.")

import os
import streamlit as st

# Read API key from Streamlit Cloud Secrets
try:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    pass

# Import RAG pipeline after configuring the API key
from ragas_evaluation.rag_pipeline import run_rag


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Groq RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)


# --------------------------------------------------
# 2. Custom CSS
# --------------------------------------------------

st.markdown("""
<style>

    .main-title {
        text-align: center;
        font-size: 35px;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: gray;
        font-size: 16px;
        margin-bottom: 30px;
    }

    .stChatMessage {
        border-radius: 12px;
    }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. Application Header
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🤖 Groq RAG Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask questions and get AI-powered answers from your knowledge base.</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# 4. Initialize Chat History
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 Welcome to my RAG chatbot. What would you like to know?",
            "contexts": []
        }
    ]


# --------------------------------------------------
# 5. Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("⚙️ Settings")

    st.write("Groq-powered RAG application")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello! 👋 Welcome to my RAG chatbot. What would you like to know?",
                "contexts": []
            }
        ]

        st.rerun()

    st.divider()

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - Streamlit
    - Groq API
    - ChromaDB
    - Sentence Transformers
    - RAGAS
    """)


# --------------------------------------------------
# 6. Display Conversation History
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Show retrieved context for assistant responses
        if message["role"] == "assistant" and message.get("contexts"):

            with st.expander("📚 View Retrieved Context"):

                for index, context in enumerate(
                    message["contexts"], start=1
                ):

                    st.markdown(f"**Document {index}**")

                    st.write(context)

                    st.divider()


# --------------------------------------------------
# 7. Chat Input
# --------------------------------------------------

question = st.chat_input("Ask me anything...")


# --------------------------------------------------
# 8. Process User Question
# --------------------------------------------------

if question:

    # Display user message
    with st.chat_message("user"):

        st.markdown(question)

    # Save user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    # Generate response using RAG pipeline
    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching knowledge base and generating answer..."):

                result = run_rag(question)

            answer = result["response"]

            contexts = result["retrieved_contexts"]

            # Display answer
            st.markdown(answer)

            # Display retrieved documents
            with st.expander("📚 View Retrieved Context"):

                if contexts:

                    for index, context in enumerate(
                        contexts, start=1
                    ):

                        st.markdown(f"**Document {index}**")

                        st.write(context)

                        st.divider()

                else:

                    st.info("No relevant documents were retrieved.")

            # Save assistant response
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "contexts": contexts
                }
            )

        except Exception as e:

            error_message = f"Something went wrong: {str(e)}"

            st.error(error_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                    "contexts": []
                }
            )