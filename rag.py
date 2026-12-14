import json
import os
import re
from functools import lru_cache

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from ingest import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL_NAME

load_dotenv()

TOP_K = 5
CANDIDATE_K = 20
RRF_K = 60

SYSTEM_INSTRUCTION = """You are a strict, grounded HR Policy Assistant for NovaPay.
Answer the user's question ONLY using the provided context chunks.
Do NOT use any outside knowledge, assumptions, or extrapolations.

Rules:
1. If the provided chunks do not contain enough information to answer the question, respond with:
   {"answer": "[not found]", "chunk_ids": []}
2. Otherwise, provide a concise, accurate answer based strictly on the chunks, and list ONLY the exact chunk IDs you used to form the answer.
3. Always respond with valid JSON in this exact schema:
   {"answer": "<string>", "chunk_ids": ["<chunk_id>", ...]}
"""


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@lru_cache(maxsize=1)
def _get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def _get_collection_and_bm25():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if collection.count() == 0:
        raise RuntimeError(
            f"ChromaDB collection '{COLLECTION_NAME}' is empty. Run 'python ingest.py' first."
        )

    data = collection.get(include=["documents", "metadatas"])
    ids = data["ids"]
    documents = data["documents"]
    metadatas = data["metadatas"]

    chunk_map = {
        cid: {"text": doc, "page": meta.get("page")}
        for cid, doc, meta in zip(ids, documents, metadatas)
    }
    tokenized_corpus = [_tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    return collection, ids, bm25, chunk_map


def retrieve_top_chunks(question: str, top_k: int = TOP_K) -> list[dict]:
    """Hybrid search combining ChromaDB vector search and BM25 via Reciprocal Rank Fusion."""
    collection, all_ids, bm25, chunk_map = _get_collection_and_bm25()
    n_candidates = min(CANDIDATE_K, len(all_ids))

    # 1. Vector search
    embed_model = _get_embedding_model()
    query_embedding = embed_model.encode([question]).tolist()
    vector_res = collection.query(
        query_embeddings=query_embedding,
        n_results=n_candidates,
    )
    vector_ids = vector_res["ids"][0] if vector_res["ids"] else []

    # 2. BM25 search
    query_tokens = _tokenize(question)
    bm25_scores = bm25.get_scores(query_tokens)
    ranked_indices = sorted(
        range(len(all_ids)), key=lambda i: bm25_scores[i], reverse=True
    )[:n_candidates]
    bm25_ids = [all_ids[i] for i in ranked_indices]

    # 3. Reciprocal Rank Fusion
    rrf_scores: dict[str, float] = {}
    for rank, cid in enumerate(vector_ids, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
    for rank, cid in enumerate(bm25_ids, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)

    top_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

    results = []
    for cid in top_ids:
        info = chunk_map[cid]
        results.append(
            {
                "chunk_id": cid,
                "page": info["page"],
                "text": info["text"],
                "rrf_score": rrf_scores[cid],
            }
        )
    return results


def _get_gemini_client() -> tuple[genai.Client, str]:
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Please configure it in your .env file."
        )
    return genai.Client(api_key=api_key), model_name


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    chunks = retrieve_top_chunks(question, top_k=TOP_K)
    retrieved_map = {c["chunk_id"]: c for c in chunks}

    context_blocks = [
        f"[Chunk ID: {c['chunk_id']} | Page: {c['page']}]\n{c['text']}"
        for c in chunks
    ]
    context_text = "\n\n---\n\n".join(context_blocks)
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {question}"

    client, model_name = _get_gemini_client()
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
    except Exception as exc:
        raise RuntimeError(f"Gemini API error: {exc}") from exc

    raw_text = (response.text or "").strip()
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse Gemini JSON response: {raw_text}") from exc

    ans_text = str(parsed.get("answer", "")).strip()
    raw_chunk_ids = parsed.get("chunk_ids", [])
    if not isinstance(raw_chunk_ids, list):
        raw_chunk_ids = []

    if ans_text == "[not found]" or not ans_text:
        return {"answer": "[not found]", "sources": []}

    valid_sources = []
    seen = set()
    for cid in raw_chunk_ids:
        if isinstance(cid, str) and cid in retrieved_map and cid not in seen:
            seen.add(cid)
            page = retrieved_map[cid]["page"]
            valid_sources.append(f"{cid} (Page {page})")

    if not valid_sources:
        return {"answer": "[not found]", "sources": []}

    return {"answer": ans_text, "sources": valid_sources}
