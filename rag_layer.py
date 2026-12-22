import uuid
import validators

from langchain_community.document_loaders import PyMuPDFLoader, JSONLoader, WebBaseLoader, CSVLoader, Docx2txtLoader, \
    PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, RecursiveJsonSplitter
import json

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from pathlib import Path

from model_embed import EmbedVectors

class RAGClient(QdrantClient):

    def __init__(self, **kwargs):
        QdrantClient.__init__(self, **kwargs)

        self.chunk_size = 1024
        self.chunks_overlap = 128
        self.context_window = 1500

        self.document_count = 0

        self.client = None
        self.embedder = EmbedVectors(embedding_dim=1024)

    def load_file(self, file_path): #Produces tokenized chunks from a retrieved file.

        file_type = Path(file_path).suffix.lower()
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
            for doc in docs:
                if not isinstance(doc.page_content, str):
                    doc.page_content = json.dumps(doc.page_content)

                doc.metadata["source"] = str(Path(file_path))
                doc.metadata["file_type"] = file_type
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

    def load_url(self, url): #Separate loader in case content is given through URL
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

    def initializeLocalClient(self, filepath):

        self.client = QdrantClient(path=filepath)

        self.client.create_collection(
            collection_name="RAG",
            vectors_config=VectorParams(
                size=1024,
                distance=Distance.COSINE
            )
        )

        return self.client

    def initializeRemoteClient(self, url):
        if validators.url(url):
            self.client = QdrantClient(url=url)
            self.client.create_collection(
                collection_name="RAG",
                vectors_config=VectorParams(
                    size=1024,
                    distance=Distance.COSINE
                )
            )
            return self.client
        else:
            print("URL is not valid")
            return None

    def saveChunksToClient(self, chunks): #Parse chunks to the client
        if self.client:
            vectors = self.embedder.generateEmbeddings(chunks)
            self.document_count += 1
            document_id = f"doc_{self.document_count}"

            points = []

            for i, (chunk, vector) in enumerate(zip(chunks, vectors)):

                point_id = uuid.uuid4()

                points.append(
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload={
                            "document_id": document_id,
                            "chunk_id": i,
                            "chunk": chunk.page_content,
                            "meta": chunk.metadata
                        }
                    )
                )

            self.client.upsert(collection_name="RAG", points=points)

        else:
            print("Chunks not saved as client was not initialized!")

    def removeDocumentFromClient(self, doc_id):
        if self.client:

            self.client.remove(collection_name="RAG", id=doc_id)

            self.document_count -= 1

        else:
            print("document not deleted as client was not initialized!")


    def search(self, query):
        if self.client:
            vectors = self.embedder.generateEmbeddings(query)

            results = self.client.query_points(
                collection_name="RAG",
                query=vectors,
                limit=5
            )

            return results
        else:
            print("Search failed as client was not initialized!")

