
import os
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Gemini API key not found in .env file")

client = genai.Client(api_key=API_KEY)

DOCUMENTS_FOLDER = Path("documents")
DATA_FOLDER = Path("data")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"


def load_documents():
    documents = []

    for file_path in DOCUMENTS_FOLDER.glob("*.txt"):
        with open(file_path, "r", encoding="utf-8") as file:
            documents.append({
                "source": file_path.name,
                "content": file.read()
            })

    return documents


def chunk_text(text):
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def prepare_chunks():
    all_chunks = []

    for document in load_documents():
        chunks = chunk_text(document["content"])

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "source": document["source"],
                "chunk_id": index + 1,
                "text": chunk
            })

    return all_chunks


def generate_embedding(text):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )

    return response.embeddings[0].values


def generate_all_embeddings(chunks):
    print("\nGenerating embeddings...")

    for chunk in chunks:
        chunk["embedding"] = generate_embedding(chunk["text"])

    return chunks


def cosine_similarity(vector1, vector2):
    vector1 = np.array(vector1)
    vector2 = np.array(vector2)

    denominator = np.linalg.norm(vector1) * np.linalg.norm(vector2)

    if denominator == 0:
        return 0.0

    return float(np.dot(vector1, vector2) / denominator)


def retrieve_documents(question, chunks, top_k=3):
    question_embedding = generate_embedding(question)

    results = []

    for chunk in chunks:
        score = cosine_similarity(
            question_embedding,
            chunk["embedding"]
        )

        results.append({
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


def generate_answer(question, retrieved_passages):

    context = ""

    for item in retrieved_passages:
        context += f"""
Source: {item['source']}
Chunk ID: {item['chunk_id']}

Passage:
{item['text']}

"""

    prompt = f"""
You are a document-based question answering assistant.

Answer the question using ONLY the information in the provided passages.

Rules:
1. Do not use outside knowledge.
2. Do not make up information.
3. If the answer is not available, reply exactly:
   I could not find this information in the provided documents.
4. Give a simple and clear answer.
5. At the end, add a Sources section.
6. Mention the exact source filename and chunk ID used.
7. Cite only the passages that support your answer.
8. If the answer is unavailable, do not add a Sources section.

Provided Passages:
{context}

Question:
{question}
"""

    print("\nGenerating answer...")

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    answer = response.text.strip()

    if "I could not find this information in the provided documents." in answer:
        return "I could not find this information in the provided documents."

    return answer


if __name__ == "__main__":

    print("Loading documents...")

    chunks = prepare_chunks()

    print("Total chunks:", len(chunks))

    chunks = generate_all_embeddings(chunks)

    DATA_FOLDER.mkdir(exist_ok=True)

    np.save(
        DATA_FOLDER / "embeddings.npy",
        np.array([chunk["embedding"] for chunk in chunks])
    )

    print("\nRAG system is ready!")

    question = input("\nEnter your question: ")

    results = retrieve_documents(question, chunks)

    print("\nRetrieved Passages:")

    for result in results:
        print("\n----------------------------")
        print("Source:", result["source"])
        print("Chunk ID:", result["chunk_id"])
        print("Similarity Score:", round(result["score"], 4))
        print("Passage:", result["text"])

    answer = generate_answer(question, results)

    print("\n========== FINAL ANSWER ==========")
    print(answer)
