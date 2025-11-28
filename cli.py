from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.embedding_model import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm_model import LLMModel
from src.rag_pipeline import RAGPipeline

# Charger les documents PDF
loader = DocumentLoader("data")
docs = loader.load_documents()

# Découper en chunks
splitter = TextSplitter()
chunks = []
for doc in docs:
    chunks.extend(splitter.split_text(doc))

# Embeddings
embedding_model = EmbeddingModel()
embeddings = embedding_model.encode(chunks)

# Vector store
dimension = len(embeddings[0])
vector_store = VectorStore(dimension)
vector_store.add_embeddings(embeddings, chunks)

# Retriever
retriever = Retriever(vector_store, embedding_model)

# LLM
llm = LLMModel()

# RAG pipeline
rag = RAGPipeline(retriever, llm)

# Test
while True:
    query = input("\nLa question : ")
    print("\nRéponse RAG :\n", rag.ask(query))
