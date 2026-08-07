import streamlit as st
import pandas as pd
import os

from langchain_core.messages import HumanMessage, AIMessage
from tools import set_dataframe, DATA_STORE
from agent import initialize_finance_agent

# Page Configuration
st.set_page_config(
    page_title="Personal Finance AI Agent",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Personal Finance AI Agent")
st.markdown("Analyze transactions, evaluate category spending, monitor budget thresholds, and generate financial reports.")

# Sidebar - Settings & File Upload
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("OpenAI API Key", type="password", help="Enter your OpenAI API key to power the agent.")
    selected_model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    
    st.divider()
    st.header("📂 Data Import")
    uploaded_file = st.file_uploader("Upload Financial CSV", type=["csv"])

    if st.button("Load Sample Financial Data"):
        sample_data = pd.DataFrame({
            "Date": ["2026-01-05", "2026-01-10", "2026-01-15", "2026-02-01", "2026-02-14", "2026-02-20"],
            "Category": ["Groceries", "Entertainment", "Utilities", "Groceries", "Dining Out", "Utilities"],
            "Description": ["Supermarket", "Movie Tickets", "Electricity Bill", "Organic Store", "Restaurant", "Water Bill"],
            "Amount": [150.50, 45.00, 120.00, 210.30, 85.50, 60.00]
        })
        set_dataframe(sample_data)
        st.success("Sample data loaded successfully!")

# Handle CSV Upload logic
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        set_dataframe(df)
        st.sidebar.success(f"Successfully loaded '{uploaded_file.name}' ({len(df)} rows).")
    except Exception as e:
        st.sidebar.error(f"Error reading CSV: {e}")

# Data Preview Section
if DATA_STORE["df"] is not None:
    with st.expander("📊 Active Dataset Preview", expanded=False):
        st.dataframe(DATA_STORE["df"], use_container_width=True)

# Chat History Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat Messages
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

# User Query Input
user_input = st.chat_input("Ask your finance agent (e.g., 'Categorize my spending and check if I exceeded a $300 monthly budget')...")

if user_input:
    active_api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not active_api_key:
        st.error("Please enter an OpenAI API Key in the sidebar to proceed.")
    elif DATA_STORE["df"] is None:
        st.warning("Please upload a CSV file or load sample data before asking questions.")
    else:
        st.session_state.messages.append(HumanMessage(content=user_input))
        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing financial data..."):
                try:
                    # Modular call via agent.py
                    agent_executor = initialize_finance_agent(
                        api_key=active_api_key,
                        model_name=selected_model
                    )

                    history = st.session_state.messages[:-1]
                    
                    response = agent_executor.invoke({
                        "input": user_input,
                        "chat_history": history
                    })

                    output_text = response.get("output", "No response generated.")
                    st.write(output_text)
                    st.session_state.messages.append(AIMessage(content=output_text))

                except Exception as e:
                    st.error(f"Execution Error: {str(e)}")