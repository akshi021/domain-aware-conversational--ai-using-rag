# advanced_rag_streamlit/app.py

import streamlit as st
import os
import io
from dotenv import load_dotenv
from rag_pipeline import RAGPipeline, OPENAI_MODEL_NAME # Import your RAG class and model name

# --- Load Environment Variables ---
load_dotenv() # Load variables from .env file
OPENAI_API_KEY_FROM_ENV = os.getenv("OPENAI_API_KEY")

# --- Page Configuration ---
st.set_page_config(page_title=f"RAG QA ({OPENAI_MODEL_NAME})", layout="wide")

# --- Helper for saving uploaded file temporarily (optional but can be useful) ---
UPLOADED_PDFS_DIR = "uploaded_pdfs"
if not os.path.exists(UPLOADED_PDFS_DIR):
    os.makedirs(UPLOADED_PDFS_DIR)

# --- Session State Initialization ---
if "rag_pipeline_instance" not in st.session_state:
    st.session_state.rag_pipeline_instance = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "current_pdf_name" not in st.session_state:
    st.session_state.current_pdf_name = None
if "processing_log" not in st.session_state:
    st.session_state.processing_log = []
if "api_key_loaded" not in st.session_state:
    st.session_state.api_key_loaded = bool(OPENAI_API_KEY_FROM_ENV)


def append_log(message):
    st.session_state.processing_log.append(message)
    
    
    


# --- Main App UI ---
st.title(f"📄 PDF Question Answering with RAG ({OPENAI_MODEL_NAME})")
st.markdown("""
Upload a PDF document, and then ask questions about its content.
This app uses Retrieval Augmented Generation (RAG) with Qdrant and OpenAI.
Your OpenAI API Key is loaded from the `.env` file.
""")

# --- Sidebar for PDF Upload and API Key ---
with st.sidebar:
    st.header("Setup")
    
    if not st.session_state.api_key_loaded:
        st.error("🔴 OpenAI API Key not found in .env file. Please create a .env file with your OPENAI_API_KEY.")
        st.stop() # Stop execution if API key is not loaded
    else:
        st.success("✅ OpenAI API Key loaded from .env")

    uploaded_pdf = st.file_uploader("Upload your PDF", type="pdf", key="pdf_uploader")

    if uploaded_pdf is not None:
        # Check if it's a new PDF
        new_pdf = (st.session_state.current_pdf_name != uploaded_pdf.name or 
                   not st.session_state.rag_pipeline_instance)

        if new_pdf:
            st.session_state.processing_log = [] # Reset log for new processing
            append_log(f"New PDF detected: {uploaded_pdf.name}")
            with st.spinner(f"Processing {uploaded_pdf.name}... This may take minutes for large PDFs."):
                try:
                    pdf_bytes_io = io.BytesIO(uploaded_pdf.getvalue())
                    st.session_state.rag_pipeline_instance = RAGPipeline(
                        pdf_file_obj=pdf_bytes_io,
                        pdf_filename=uploaded_pdf.name,
                        openai_api_key=OPENAI_API_KEY_FROM_ENV, # Use key from .env
                        progress_callback=append_log
                    )
                    st.session_state.pdf_processed = True
                    st.session_state.current_pdf_name = uploaded_pdf.name
                    st.session_state.messages = [] # Clear chat history for new PDF
                    st.success(f"✅ PDF '{uploaded_pdf.name}' processed!")
                    append_log(f"PDF '{uploaded_pdf.name}' processed successfully!")
                except Exception as e:
                    st.error(f"Error processing PDF: {e}")
                    append_log(f"Error processing PDF: {e}")
                    st.session_state.pdf_processed = False
                    st.session_state.rag_pipeline_instance = None
        elif not st.session_state.pdf_processed and st.session_state.rag_pipeline_instance:
             append_log(f"Re-attempting process for {uploaded_pdf.name} or already loaded.")
             # This logic might need refinement depending on exact desired behavior for re-uploads of same file

    elif st.session_state.pdf_processed and not uploaded_pdf:
        append_log("PDF uploader is empty. Previous context may be active.")
        # No action needed, just info

    if st.session_state.rag_pipeline_instance:
        if st.button("Clear Current PDF Data & Chat"):
            with st.spinner(f"Deleting data for {st.session_state.current_pdf_name}..."):
                append_log(f"Attempting to delete collection for {st.session_state.current_pdf_name}")
                st.session_state.rag_pipeline_instance.delete_collection_data()
                st.session_state.rag_pipeline_instance = None
                st.session_state.pdf_processed = False
                st.session_state.current_pdf_name = None
                st.session_state.messages = []
                st.session_state.processing_log = ["PDF data cleared."]
                st.success("PDF data and chat cleared. Upload a new PDF or re-upload.")
                st.rerun()

    st.markdown("---")
    st.subheader("Processing Log")
    # Use a unique key for the text_area if it's updated dynamically
    log_content_for_display = "\n".join(st.session_state.processing_log)
    st.text_area("Logs", value=log_content_for_display, height=200, disabled=True, key="log_display_area")


# --- Chat Interface ---
if st.session_state.pdf_processed and st.session_state.rag_pipeline_instance:
    st.header(f"Ask Questions about: {st.session_state.current_pdf_name}")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "contexts" in message and message["contexts"]:
                with st.expander("Show Context Used", expanded=False):
                    for i, ctx in enumerate(message["contexts"]):
                        st.markdown(f"**Context {i+1} (Page: {ctx.get('page_number', 'N/A')}, Score: {ctx.get('score', 0):.4f}):**")
                        st.caption(ctx.get('text', 'N/A')[:300] + "...")

    if prompt := st.chat_input("Your question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response_content = ""
            with st.spinner("Thinking..."):
                try:
                    rag_instance = st.session_state.rag_pipeline_instance
                    response_data = rag_instance.ask(prompt)
                    
                    full_response_content = response_data["answer"]
                    contexts_used = response_data["contexts"]
                    
                    message_placeholder.markdown(full_response_content)
                    
                    if contexts_used:
                        with st.expander("Show Context Used for this Answer", expanded=False):
                            for i, ctx in enumerate(contexts_used):
                                st.markdown(f"**Context {i+1} (Page: {ctx.get('page_number', 'N/A')}, Score: {ctx.get('score', 0):.4f}):**")
                                st.caption(ctx.get('text', 'N/A')[:300] + "...")
                    
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": full_response_content,
                        "contexts": contexts_used
                    })

                except Exception as e:
                    error_message = f"An error occurred: {e}"
                    append_log(f"Error during Q&A: {error_message}")
                    message_placeholder.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message, "contexts": []})

elif not st.session_state.api_key_loaded:
    st.error("OpenAI API Key is missing. Please set it in your .env file.")
else:
    st.info("Please upload a PDF document using the sidebar to begin.")