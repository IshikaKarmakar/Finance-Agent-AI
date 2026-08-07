import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, AIMessage
from tools import set_dataframe, DATA_STORE
from agent import initialize_finance_agent

# ----------------------------
# Page Configuration
# ----------------------------

st.set_page_config(
    page_title="Personal Finance AI Agent",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Personal Finance AI Agent")
st.markdown(
    "Analyze transactions, evaluate category spending, monitor budget thresholds, and generate financial reports."
)

# ----------------------------
# Sidebar
# ----------------------------

with st.sidebar:

    st.header("⚙️ Configuration")

    api_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        help="Paste your Gemini API Key or leave blank to use the .env file."
    )

    selected_model = st.selectbox(
        "Gemini Model",
        [
            "gemini-3.6-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.0-flash"
        ],
        index=0
    )

    st.divider()

    st.header("📂 Data Import")

    uploaded_file = st.file_uploader(
        "Upload Financial CSV",
        type=["csv"]
    )

    if st.button("Load Sample Financial Data"):

        sample_data = pd.DataFrame({
            "Date": [
                "2026-01-05",
                "2026-01-10",
                "2026-01-15",
                "2026-02-01",
                "2026-02-14",
                "2026-02-20"
            ],
            "Category": [
                "Groceries",
                "Entertainment",
                "Utilities",
                "Groceries",
                "Dining Out",
                "Utilities"
            ],
            "Description": [
                "Supermarket",
                "Movie Tickets",
                "Electricity Bill",
                "Organic Store",
                "Restaurant",
                "Water Bill"
            ],
            "Amount": [
                150.50,
                45.00,
                120.00,
                210.30,
                85.50,
                60.00
            ]
        })

        set_dataframe(sample_data)
        st.success("Sample dataset loaded successfully.")

# ----------------------------
# CSV Upload
# ----------------------------

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        set_dataframe(df)
        st.sidebar.success(f"Loaded {uploaded_file.name} ({len(df)} rows)")
    except Exception as e:
        st.sidebar.error(str(e))

# ----------------------------
# Dataset Preview
# ----------------------------

if DATA_STORE["df"] is not None:
    with st.expander("📊 Dataset Preview"):
        st.dataframe(DATA_STORE["df"], use_container_width=True)

# ----------------------------
# Chat History
# ----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

# ----------------------------
# Chat Input
# ----------------------------

user_input = st.chat_input("Ask your finance assistant...")

if user_input:

    active_api_key = api_key or os.getenv("GOOGLE_API_KEY")

    if not active_api_key:
        st.error("Google Gemini API Key not found.")

    elif DATA_STORE["df"] is None:
        st.warning("Upload a CSV or load sample data first.")

    else:

        st.session_state.messages.append(
            HumanMessage(content=user_input)
        )

        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):

            with st.spinner("Analyzing..."):

                try:

                    agent = initialize_finance_agent(
                        api_key=active_api_key,
                        model_name=selected_model
                    )

                    response = agent.invoke(
                        {
                            "input": user_input,
                            "chat_history": st.session_state.messages[:-1]
                        }
                    )

                    output = response.get("output", "No response.")

                    st.write(output)

                    st.session_state.messages.append(
                        AIMessage(content=output)
                    )

                except Exception as e:
                    st.error(f"Execution Error: {e}")