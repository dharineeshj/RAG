from sentence_transformers import SentenceTransformer
from RAG.webscrapper import scrapper
import numpy as np
import faiss

print("Loading sentence transformer model: BAAI/bge-large-en-v1.5...")
model = SentenceTransformer("BAAI/bge-large-en-v1.5")

def chunk_processing(texts):
    chunks = []
    chunk_size = 1500
    overlap = 300

    for i in range(0, len(texts), chunk_size - overlap):
        chunks.append(texts[i:i + chunk_size])
    print(f"size of scraped data {len(texts)}")
    print(f"Split text into {len(chunks)} chunks.")
    return chunks

def build_faiss_index(chunks):
    print("🔎 Encoding chunks...")
    embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    print(f"Embedding dimension: {dim}")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    print("FAISS index built successfully.")
    return index, chunks

def retrieve_relevant_chunks(question, index, chunks, k=5):
    print(f"\nRetrieving chunks for: '{question}'")
    instructed_question = f"Represent this sentence for searching relevant passages: {question}"
    q_embed = model.encode([instructed_question], convert_to_numpy=True)
    faiss.normalize_L2(q_embed)

    D, I = index.search(q_embed.astype("float32"), k=k)

    retrieved_data = ""
    for i, idx in enumerate(I[0]):
        if idx != -1 and idx < len(chunks):
            retrieved_data += f"{chunks[idx]}\t"

    return retrieved_data

def retrieve_context_for_question(question):
    print("\nScraping web for information...")
    scraped_texts = scrapper(question, 5)

    if not scraped_texts:
        print("No information found.")
        return ""

    chunks = chunk_processing(scraped_texts)
    index, loaded_chunks = build_faiss_index(chunks)
    relevant_context = retrieve_relevant_chunks(question, index, loaded_chunks)
    return relevant_context
