import os
import faiss
import numpy as np
from google import genai
from dotenv import load_dotenv
from parser import extract_resume_text

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def chunk_text(text: str, chunk_size: int = 300) -> list[str]:
    """Text ko chhote-chhote word-based chunks mein todta hai"""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def get_embedding(text: str) -> list[float]:
    """Ek text ka embedding vector Gemini se leta hai"""
    result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=text
)
    return result.embeddings[0].values

def build_faiss_index(chunks: list[str]):
    """Saare chunks ke embeddings banakar FAISS index mein store karta hai"""
    embeddings = [get_embedding(chunk) for chunk in chunks]
    embeddings_array = np.array(embeddings).astype("float32")

    dimension = embeddings_array.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings_array)

    return index

def search_relevant_chunks(index, chunks: list[str], jd_text: str, top_k: int = 3) -> list[str]:
    """JD ka embedding banakar FAISS index se top-k relevant resume chunks dhoondta hai"""
    jd_embedding = get_embedding(jd_text)
    jd_vector = np.array([jd_embedding]).astype("float32")

    distances, indices = index.search(jd_vector, top_k)

    relevant_chunks = [chunks[i] for i in indices[0]]
    return relevant_chunks
    
# Test karne ke liye
if __name__ == "__main__":
    resume_text = extract_resume_text("resume.pdf")
    chunks = chunk_text(resume_text)
    print(f"Total chunks: {len(chunks)}")

    index = build_faiss_index(chunks)
    print(f"FAISS index banaya, total vectors: {index.ntotal}")

    # Test JD
    sample_jd = """
    We are looking for a Python developer with experience in AI/ML,
    LangGraph, RAG pipelines, and FastAPI. Must know vector databases
    and have experience building agentic AI systems.
    """

    relevant = search_relevant_chunks(index, chunks, sample_jd, top_k=2)
    print("\n--- Sabse relevant resume chunks ---")
    for i, chunk in enumerate(relevant, 1):
        print(f"\nChunk {i}:\n{chunk[:200]}...")