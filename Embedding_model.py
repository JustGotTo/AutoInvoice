import ollama

class EmbedVectors():
    def __init__(self, embedding_dim=1024):
        self.embedding_dim = embedding_dim

    def generateEmbeddings(self, text):
        response = ollama.embed(
            model="qwen3-embedding:0.6b",
            input=text
        )

        vectors = response["embeddings"]
        if len(vectors[0]) == self.embedding_dim:
            return vectors
        else:
            print("Embedding dimension mismatch")
            return None

    def getEmbeddingDim(self):
        return self.embedding_dim


