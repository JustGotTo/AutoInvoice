import ollama
from langchain_core.documents import Document

class EmbedVectors():
    def __init__(self, embedding_dim=1024, model="qwen3-embedding:0.6b"):
        self.embedding_dim = embedding_dim
        self.model=model

    def generateEmbeddings(self, text):

        if not text: #Check if input is provided
            return None

        if isinstance (text, Document): #Check if text is of Document type
            text = [text]

        else: #Return empty list if type is not Document
            return []


        contents = [content.page_content for content in text]



        response = ollama.embed(
            model=self.model,
            input=contents
        )

        vectors = response["embeddings"]
        if len(vectors[0]) == self.embedding_dim:
            return vectors
        else:
            print("Embedding dimension mismatch")
            return None

    def getEmbeddingDim(self):
        return self.embedding_dim


