import os
from functools import lru_cache
from typing import List


@lru_cache(maxsize=1)
def _load_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        encode_kwargs={'normalize_embeddings': True}
    )


class CupertinoRAG:
    def __init__(self, vectorstore_dir: str = 'data/vectorstore'):
        self.vectorstore_dir = vectorstore_dir
        self.vectorstore = None
        self._text_splitter = None

    @property
    def embeddings(self):
        return _load_embeddings()

    @property
    def text_splitter(self):
        if self._text_splitter is None:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            self._text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=80,
                separators=["\n\n", "\n", ". ", " "]
            )
        return self._text_splitter

    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extracts all text from a PDF file using PyMuPDF."""
        import fitz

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
        from langchain_community.vectorstores import FAISS
        from langchain_core.documents import Document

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
        if self.vectorstore is None:
            if os.path.exists(self.vectorstore_dir):
                from langchain_community.vectorstores import FAISS

                self.vectorstore = FAISS.load_local(
                    self.vectorstore_dir,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                raise FileNotFoundError(
                    f"Vector database does not exist: {self.vectorstore_dir}"
                )
        return self.vectorstore.similarity_search_with_score(query, k=k)
