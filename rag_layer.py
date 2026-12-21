from langchain_community.document_loaders import PyMuPDFLoader, JSONLoader, WebBaseLoader, CSVLoader, Docx2txtLoader, \
    PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, RecursiveJsonSplitter

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

from pathlib import Path

from model_embed import EmbedVectors

class RAGClient(QdrantClient):

    def __init__(self, **kwargs):
        QdrantClient.__init__(self, **kwargs)

        self.chunk_size = 1024
        self.chunks_overlap = 128
        self.context_window = 1500

        self.client = None
        self.embedder = EmbedVectors(embedding_dim=self.chunk_size)

    def load_file(self, file_path):

        file_type = Path(file_path).suffix
        if file_type == '.docx':
            loader = Docx2txtLoader(file_path)
            docs = loader.load()

            #splitting data recursively
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunks_overlap=self.chunks_overlap,
                length_function=len
            )
            chunks = splitter.split_documents(docs)


        elif file_type == '.json':
            loader = JSONLoader(file_path,
                                jq_schema=".[].content",
                                text_content=True)
            docs = loader.load()
            splitter = RecursiveJsonSplitter(max_chunk_size=self.chunk_size)

            chunks = splitter.split_json(json_data=docs)

        elif file_type == '.csv':
            loader = CSVLoader(file_path)
            docs = loader.load()
            if len(docs) > self.context_window:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunks_overlap=self.chunks_overlap
                )

                chunks = splitter.split_documents(docs)
            else:
                #In case length of docs is smaller than context window.
                chunks = docs

        elif file_type == '.pdf':
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunks_overlap=self.chunks_overlap,
            )
            chunks = splitter.split_documents(docs)

        else:
            print('File type not supported yet!')
            return None

        return chunks

    def load_url(self, url):
        loader = WebBaseLoader(url)
        data_pages = loader.load_and_split()
        texts = []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunks_overlap,
        )

        for page in data_pages:
            text = splitter.split_text(page.text)
            texts.append(text)

        return texts

    def initializeClient(self, filepath):

        self.client = QdrantClient(path=filepath)

        self.client.create_collection(
            collection_name="RAG",
            vectors_config=VectorParams(
                size=1024,
                distance=Distance.COSINE
            )
        )

        return self.client


    def saveChunksToClient(self, chunks, client):
        if client:
            for chunk in chunks:
                client.save_chunk(chunk)
        else:
            print("Chunks not saved as client was not initialized!")


