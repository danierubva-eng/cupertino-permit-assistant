import os
from typing import List, Dict, Any
import fitz  # PyMuPDF
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class CupertinoRAG:
    def __init__(self, vectorstore_dir: str = 'data/vectorstore'):
        self.vectorstore_dir = vectorstore_dir
        self.embeddings = HuggingFaceEmbeddings(
            model_name='sentence-transformers/all-MiniLM-L6-v2',
            encode_kwargs={'normalize_embeddings': True}
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " "]
        )
        self.vectorstore = None

    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extracts all text from a PDF file using PyMuPDF."""
        text = ""
        with fitz.open(file_path) as doc:
            for page in doc:
                text += page.get_text() + "\n"
        return text

    def ingest_pdfs_from_folder(self, folder_path: str):
        """Scans a directory for PDFs, extracts and indexes their contents."""
        documents_dict = []
        if os.path.exists(folder_path):
            for file_name in os.listdir(folder_path):
                if file_name.lower().endswith('.pdf'):
                    file_path = os.path.join(folder_path, file_name)
                    try:
                        text = self.extract_text_from_pdf(file_path)
                        documents_dict.append({
                            'source': file_name,
                            'text': text
                        })
                        print(f"Extracted text from PDF: {file_name}")
                    except Exception as e:
                        print(f"Error reading {file_name}: {str(e)}")
        if documents_dict:
            self.ingest_raw_texts(documents_dict)

    def ingest_raw_texts(self, documents_dict: List[dict]):
        langchain_docs = []
        for doc in documents_dict:
            chunks = self.text_splitter.split_text(doc['text'])
            for chunk in chunks:
                langchain_docs.append(
                    Document(page_content=chunk, metadata={'source': doc['source']})
                )
        self.vectorstore = FAISS.from_documents(langchain_docs, self.embeddings)
        os.makedirs(self.vectorstore_dir, exist_ok=True)
        self.vectorstore.save_local(self.vectorstore_dir)
        print(f"Successfully built and saved vector database to: {self.vectorstore_dir}")

    def retrieve_precedents(self, query: str, k: int = 3):
        if not self.vectorstore:
            if os.path.exists(self.vectorstore_dir):
                self.vectorstore = FAISS.load_local(
                    self.vectorstore_dir,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                raise RuntimeError("Vector database does not exist.")
        return self.vectorstore.similarity_search_with_score(query, k=k)
