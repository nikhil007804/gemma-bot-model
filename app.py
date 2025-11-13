import streamlit as st
import ollama
import time

# Configure Streamlit page
st.set_page_config(
    page_title="Gemma Chat Assistant",
    page_icon="🤖",
    layout="wide"
)

# Title and description
st.title("🤖 Gemma Chat Assistant")
st.markdown("Ask any question and get intelligent responses powered by Gemma via Ollama")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("What would you like to know?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response from Gemma
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            # Call Ollama with streaming for faster response
            stream = ollama.chat(
                model='gemma:2b',
                messages=[
                    {
                        'role': 'user',
                        'content': prompt,
                    },
                ],
                stream=True,
            )
            
            # Stream the response
            for chunk in stream:
                if 'message' in chunk and 'content' in chunk['message']:
                    full_response += chunk['message']['content']
                    message_placeholder.markdown(full_response + "▌")
            
            # Final response without cursor
            message_placeholder.markdown(full_response)
            
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            
        except Exception as e:
            error_message = f"Error: {str(e)}"
            message_placeholder.error(error_message)
            st.info("Make sure Ollama is running and the Gemma model is available. You can pull it with: `ollama pull gemma:2b`")

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ Information")
    st.markdown("""
    **Model:** Gemma 2B
    
    **Requirements:**
    - Ollama must be running
    - Gemma model must be pulled
    
    **Commands to setup:**
    ```bash
    ollama pull gemma:2b
    ```
    """)
    
    # Clear chat button
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    
    # Model status check
    st.subheader("🔍 Model Status")
    try:
        models = ollama.list()
        model_names = [model['name'] for model in models['models']]
        if 'gemma:2b' in model_names:
            st.success("✅ Gemma model available")
        else:
            st.warning("⚠️ Gemma model not found")
            st.info("Run: `ollama pull gemma:2b`")
    except Exception as e:
        st.error("❌ Cannot connect to Ollama")
        st.info("Make sure Ollama is running")