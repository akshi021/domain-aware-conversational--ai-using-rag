# advanced_rag_streamlit/rag_pipeline.py
#hii bro -i have done this while half sleeping still this vennila flow works good ,looking for further enhancement
#bro keep only api key in the env ,if u want call it from the config 
#fruther enhancement -multiple pdf handling functions has to be addedd
import os
import re
import uuid
from typing import List, Dict, Any, Tuple, Union
import io

import pdfplumber
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import tiktoken
from dotenv import load_dotenv # Import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Configuration (can be overridden by Streamlit app if needed) ---
QDRANT_STORAGE_PATH = "./qdrant_data"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
QDRANT_VECTOR_SIZE = 384 # Dimension of 'all-MiniLM-L6-v2'

# Updated for gpt-4o-mini
OPENAI_MODEL_NAME = "gpt-4o-mini"
# gpt-4o-mini has 128k context window. We'll use a smaller practical limit for RAG.
MAX_PROMPT_TOKENS_FOR_OPENAI = 16000 # Increased token limit for context

CHUNK_SIZE_CHARS = 1000 # Keep as is, or adjust based on typical document structure
CHUNK_OVERLAP_CHARS = 150
TOP_K_RESULTS = 5 # Retrieve more results for better context with larger window

# --- Helper Functions (Token counting, text cleaning, chunking) ---
TOKENIZER = None
def get_tokenizer(model_name: str = OPENAI_MODEL_NAME):
    global TOKENIZER
    if TOKENIZER is None:
        try:
            TOKENIZER = tiktoken.encoding_for_model(model_name)
        except KeyError:
            print(f"Warning: No exact tokenizer found for {model_name}. Using cl100k_base.")
            TOKENIZER = tiktoken.get_encoding("cl100k_base")
    return TOKENIZER

def count_tokens(text: str) -> int:
    tokenizer = get_tokenizer()
    return len(tokenizer.encode(text))

def clean_text(text: str) -> str:
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def advanced_chunk_text(full_text: str, target_chunk_size_chars: int, overlap_chars: int) -> List[Dict[str, Any]]:
    if not full_text:
        return []
    sentence_delimiters = ['.', '!', '?', '\n\n', '\r\n\r\n']
    regex_pattern = '|'.join(map(re.escape, sentence_delimiters))
    raw_sentences = re.split(f'({regex_pattern})', full_text)
    
    sentences = []
    for i in range(0, len(raw_sentences), 2):
        sentence_part = raw_sentences[i]
        delimiter_part = raw_sentences[i+1] if i+1 < len(raw_sentences) else ""
        if sentence_part:
            sentences.append(sentence_part + delimiter_part)

    chunks_with_metadata = []
    current_chunk_text = ""
    chunk_idx_counter = 0

    for i, sentence in enumerate(sentences):
        sentence_len_chars = len(sentence)
        current_chunk_len_chars = len(current_chunk_text)

        if current_chunk_len_chars + sentence_len_chars <= target_chunk_size_chars or not current_chunk_text:
            current_chunk_text += sentence
        else:
            chunks_with_metadata.append({
                "text": current_chunk_text.strip(),
                "chunk_index": chunk_idx_counter
            })
            chunk_idx_counter += 1
            overlap_start_index = max(0, len(current_chunk_text) - overlap_chars)
            overlap_text = current_chunk_text[overlap_start_index:]
            current_chunk_text = overlap_text + sentence
            
            if len(current_chunk_text) > target_chunk_size_chars * 1.5 and overlap_text == sentence: # sentence itself is huge
                sub_sentence_chunks = [sentence[j:j+target_chunk_size_chars] for j in range(0, len(sentence), target_chunk_size_chars - overlap_chars)]
                for s_idx, s_chunk in enumerate(sub_sentence_chunks[:-1]): # all but last
                    chunks_with_metadata.append({
                        "text": s_chunk.strip(),
                        "chunk_index": chunk_idx_counter + s_idx # Ensure unique chunk_index
                    })
                chunk_idx_counter += len(sub_sentence_chunks[:-1]) # Increment counter correctly
                current_chunk_text = sub_sentence_chunks[-1] if sub_sentence_chunks else ""


    if current_chunk_text:
        chunks_with_metadata.append({
            "text": current_chunk_text.strip(),
            "chunk_index": chunk_idx_counter
        })
    return [c for c in chunks_with_metadata if c["text"]]


class RAGPipeline:
    def __init__(self, pdf_file_obj: Union[str, io.BytesIO], pdf_filename: str, openai_api_key: str, progress_callback=None):
        self.pdf_file_obj = pdf_file_obj
        self.pdf_filename = pdf_filename
        self.openai_api_key = openai_api_key # API key passed from Streamlit app
        self.progress_callback = progress_callback

        safe_filename = re.sub(r'[^\w-]', '_', self.pdf_filename.lower())
        self.collection_name = f"{safe_filename}_embeddings".replace(".pdf_embeddings", "_pdf_embeddings")
        
        self._log(f"Initializing RAG pipeline for: {self.pdf_filename}")
        self._log(f"Qdrant collection name: {self.collection_name}")

        if QDRANT_STORAGE_PATH == ":memory:":
            self._log("Using in-memory Qdrant.")
            self.qdrant_client = QdrantClient(location=":memory:")
        else:
            if not os.path.exists(QDRANT_STORAGE_PATH):
                os.makedirs(QDRANT_STORAGE_PATH, exist_ok=True)
                self._log(f"Created Qdrant storage directory: {QDRANT_STORAGE_PATH}")
            self._log(f"Using local Qdrant at: {QDRANT_STORAGE_PATH}")
            self.qdrant_client = QdrantClient(path=QDRANT_STORAGE_PATH)

        self._log(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self._log("Embedding model loaded.")

        # Ensure API key is present before initializing OpenAI client
        if not self.openai_api_key:
            error_msg = "OpenAI API key not provided to RAGPipeline."
            self._log(error_msg)
            raise ValueError(error_msg)
        self.openai_client = OpenAI(api_key=self.openai_api_key)
        
        self._prepare_qdrant_collection()

    def _log(self, message: str):
        print(message)
        if self.progress_callback:
            self.progress_callback(message)

    def _prepare_qdrant_collection(self):
        try:
            self.qdrant_client.get_collection(collection_name=self.collection_name)
            self._log(f"Collection '{self.collection_name}' already exists.")
        except Exception as e:
            if "not found" in str(e).lower() or "404" in str(e) or isinstance(e, ValueError):
                self._log(f"Collection '{self.collection_name}' not found. Creating and ingesting PDF...")
                self._create_collection()
                self.ingest_pdf()
            else:
                self._log(f"Error checking collection: {e}")
                raise

    def _create_collection(self):
        self.qdrant_client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=QDRANT_VECTOR_SIZE, distance=models.Distance.COSINE)
        )
        self._log(f"Collection '{self.collection_name}' created.")

    def ingest_pdf(self):
        self._log(f"Starting ingestion for {self.pdf_filename}...")
        extracted_text_by_page: List[Dict[str, Any]] = []
        try:
            if isinstance(self.pdf_file_obj, str):
                 pdf_source = self.pdf_file_obj
            else:
                self.pdf_file_obj.seek(0)
                pdf_source = self.pdf_file_obj

            with pdfplumber.open(pdf_source) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text:
                        cleaned_page_text = clean_text(text)
                        extracted_text_by_page.append({
                            "page_number": i + 1,
                            "text": cleaned_page_text
                        })
            self._log(f"Extracted text from {len(extracted_text_by_page)} pages.")
        except Exception as e:
            self._log(f"Error reading PDF {self.pdf_filename}: {e}")
            raise

        if not extracted_text_by_page:
            self._log("No text extracted from PDF.")
            return

        all_doc_chunks: List[Dict[str, Any]] = []
        doc_chunk_offset = 0
        for page_content in extracted_text_by_page:
            page_text = page_content["text"]
            page_num = page_content["page_number"]
            raw_chunks_on_page = advanced_chunk_text(page_text, CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS)
            for chunk_dict in raw_chunks_on_page:
                chunk_dict["page_number"] = page_num
                chunk_dict["source_document"] = self.pdf_filename
                chunk_dict["doc_chunk_index"] = doc_chunk_offset + chunk_dict["chunk_index"]
                all_doc_chunks.append(chunk_dict)
            doc_chunk_offset += len(raw_chunks_on_page)
        
        self._log(f"Created {len(all_doc_chunks)} chunks.")
        if not all_doc_chunks: return

        chunk_texts = [chunk['text'] for chunk in all_doc_chunks]
        self._log("Generating embeddings (this may take a while)...")
        embeddings = self.embedding_model.encode(chunk_texts, show_progress_bar=False, batch_size=64)
        self._log(f"Generated {len(embeddings)} embeddings.")

        points_to_upsert = [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=embeddings[i].tolist(),
                payload={
                    "text": chunk_data["text"],
                    "page_number": chunk_data.get("page_number", -1),
                    "doc_chunk_index": chunk_data.get("doc_chunk_index", -1),
                    "source_document": chunk_data.get("source_document", self.pdf_filename)
                }
            ) for i, chunk_data in enumerate(all_doc_chunks)
        ]

        if points_to_upsert:
            self._log(f"Upserting {len(points_to_upsert)} points to Qdrant...")
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=points_to_upsert,
                wait=True
            )
            self._log("Ingestion complete.")
        else:
            self._log("No points to upsert.")
            
    def retrieve_relevant_chunks(self, question: str, top_k: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
        question_embedding = self.embedding_model.encode(question).tolist()
        search_results = self.qdrant_client.search(
            collection_name=self.collection_name,
            query_vector=question_embedding,
            limit=top_k,
            with_payload=True
        )
        return [{
                "text": hit.payload.get("text", ""),
                "score": hit.score,
                "page_number": hit.payload.get("page_number", -1),
                "source_document": hit.payload.get("source_document", self.pdf_filename)
            } for hit in search_results]

    def generate_answer(self, question: str, context_chunks: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
        if not context_chunks:
            return "I could not find relevant information in the document.", []

        context_str = ""
        current_context_tokens = 0
        final_context_chunks_used = []

        base_prompt_template = """You are an AI assistant. Answer the 'USER'S QUESTION' based ONLY on the 'DOCUMENT CONTEXT' provided.
If the answer is not found in the context, state "I cannot answer this question based on the provided document."
Be concise. Cite page numbers if available from context, e.g., (Page X).

DOCUMENT CONTEXT:
---
{context_str}
---

USER'S QUESTION: {question}

ASSISTANT'S ANSWER:
"""
        prompt_structure_text = base_prompt_template.replace("{context_str}", "").replace("{question}", "")
        prompt_structure_tokens = count_tokens(prompt_structure_text)
        question_tokens = count_tokens(question)
        # Leave a generous buffer for the answer itself, especially with larger models
        answer_buffer_tokens = 1000 # Increased buffer for potentially longer answers from gpt-4o-mini
        available_tokens_for_context = MAX_PROMPT_TOKENS_FOR_OPENAI - prompt_structure_tokens - question_tokens - answer_buffer_tokens

        for chunk_data in context_chunks:
            page_info = f" (From Page {chunk_data['page_number']})" if chunk_data.get('page_number', -1) > 0 else ""
            context_chunk_for_prompt = f"Context{page_info}:\n{chunk_data['text']}\n---\n"
            chunk_tokens = count_tokens(context_chunk_for_prompt)

            if current_context_tokens + chunk_tokens <= available_tokens_for_context:
                context_str += context_chunk_for_prompt
                current_context_tokens += chunk_tokens
                final_context_chunks_used.append(chunk_data)
            else:
                self._log(f"Context limit reached. Used {len(final_context_chunks_used)} chunks. Available tokens for context: {available_tokens_for_context}, Current context tokens: {current_context_tokens}")
                break
        
        if not final_context_chunks_used:
             self._log("No context chunks could be fitted into the prompt or no chunks were provided.")
             return "Relevant information was too large for context window or no chunks used.", []

        final_prompt = base_prompt_template.format(context_str=context_str.strip(), question=question)
        
        # self._log(f"DEBUG: Final prompt to LLM (approx {count_tokens(final_prompt)} tokens):\n{final_prompt[:500]}...")

        try:
            response = self.openai_client.chat.completions.create(
                model=OPENAI_MODEL_NAME, # Uses the globally defined model name
                messages=[{"role": "user", "content": final_prompt}],
                temperature=0.1, 
                max_tokens=min(4000, MAX_PROMPT_TOKENS_FOR_OPENAI - count_tokens(final_prompt) - 50) # Ensure max_tokens is reasonable
            )
            answer = response.choices[0].message.content.strip()
            return answer, final_context_chunks_used
        except Exception as e:
            self._log(f"Error calling OpenAI API: {e}")
            return f"Error generating answer: {e}", final_context_chunks_used

    def ask(self, question: str) -> Dict[str, Any]:
        self._log(f"\nProcessing question: {question}")
        retrieved_chunks = self.retrieve_relevant_chunks(question, top_k=TOP_K_RESULTS)
        
        if not retrieved_chunks:
            return {
                "question": question,
                "answer": "No relevant chunks found in the document.",
                "contexts": []
            }
        
        answer, used_context_chunks = self.generate_answer(question, retrieved_chunks)
        self._log(f"Answer: {answer}")
        
        return {
            "question": question,
            "answer": answer,
            "contexts": [{
                "text": c["text"], 
                "page_number": c["page_number"], 
                "score": c.get("score")
            } for c in used_context_chunks]
        }

    def delete_collection_data(self):
        try:
            self.qdrant_client.delete_collection(collection_name=self.collection_name)
            self._log(f"Successfully deleted Qdrant collection: {self.collection_name}")
        except Exception as e:
            if "not found" in str(e).lower() or "404" in str(e) or isinstance(e, ValueError):
                self._log(f"Collection {self.collection_name} not found, nothing to delete.")
            else:
                self._log(f"Error deleting collection {self.collection_name}: {e}")