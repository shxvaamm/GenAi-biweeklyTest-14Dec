# NovaPay HR Policy Assistant (RAG)

A Retrieval-Augmented Generation (RAG) assistant for NovaPay's 50-page Global Human Resources, Compensation & Benefits Manual (`data/novapay_global_hr_manual_50p.pdf`). Built with `pypdf`, `sentence-transformers` (`all-MiniLM-L6-v2`), `chromadb`, `rank-bm25`, and Google Gemini (`gemini-3.5-flash-lite`) via `google-genai`.

## RAG Architecture & Workflow

```mermaid
flowchart TD
    A["data/novapay_global_hr_manual_50p.pdf (50 pages)"] --> B["ingest.py: pypdf page-by-page extraction"]
    B --> C["Strip repeating headers & footers"]
    C --> D["Chunking (~800 chars, 150 overlap, no cross-page splits)"]
    D --> E["Local Embeddings: all-MiniLM-L6-v2"]
    E --> F["ChromaDB PersistentClient (./chroma_db, cosine)"]

    Q["User Question"] --> V["Vector Search (Top 20)"]
    Q --> BM["BM25 Keyword Search (Top 20)"]
    F --> V
    F --> BM
    V --> RRF["Reciprocal Rank Fusion (Top 5 chunks)"]
    BM --> RRF
    RRF --> LLM["Gemini (gemini-3.5-flash-lite) strict JSON"]
    LLM --> OUT["answer(question) -> {answer, sources}"]
```

## How It Works

1. **PDF Ingestion (`ingest.py`)**:
   - Uses `pypdf.PdfReader` to extract text page by page while preserving 1-based page numbers.
   - Strips repeating page headers (`NovaPay Global Human Resources...`, `Document Page X of 50`) and footers (`Page X of 50 | Confidential Assessment Corpus - Do Not Distribute`).
2. **Text Chunking (`ingest.py`)**:
   - Splits each page's cleaned text into chunks of ~800 characters with 150-character overlap, breaking on newlines/spaces when possible.
   - Never allows a chunk to cross a page boundary.
   - Assigns each chunk a deterministic ID (`p<page>_c<chunk>`, e.g., `p11_c0`) and metadata (`{"page": <int>, "chunk_id": <str>}`).
3. **Embeddings & ChromaDB (`ingest.py`)**:
   - Generates 384-dimensional embeddings locally using `sentence-transformers` (`all-MiniLM-L6-v2`).
   - Stores chunks and embeddings in a persistent ChromaDB collection (`./chroma_db`, `hnsw:space: cosine`).
   - On subsequent runs, if the collection already contains data, it loads directly without re-embedding. Use `python ingest.py --rebuild` to force re-ingestion.
4. **Hybrid Retrieval & Strict Grounding (`rag.py`)**:
   - Combines ChromaDB cosine vector search with `rank-bm25` (`BM25Okapi`) using Reciprocal Rank Fusion (RRF) and selects the top 5 chunks. This overcomes near-identical boilerplate across the 50 pages.
   - Prompts `gemini-3.5-flash-lite` to return strict JSON (`{"answer": ..., "chunk_ids": [...]}`) using only the retrieved chunks.
   - Validates that returned `chunk_ids` were actually retrieved; if no valid source exists or the answer is missing from context, returns `{"answer": "[not found]", "sources": []}`.

## Setup & Run

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and set your GEMINI_API_KEY (GEMINI_MODEL=gemini-3.5-flash-lite)

# 4. Ingest PDF into ChromaDB (add --rebuild to force re-embedding)
python ingest.py

# 5. Run the 5 assessment questions (writes outputs/results.json and outputs/results.md)
python main.py

# 6. Ask a custom question
python main.py -q "What is the cliff period for Band-3 ESOPs?"
```

## Assessment Results (Q1–Q5)

### Generated Outputs & Sources

- **Q1.** *What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?*
  - **Answer:** All Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters.
  - **Sources:** `p11_c0 (Page 11)`

- **Q2.** *Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?*
  - **Answer:** `[not found]`
  - **Sources:** `[]`

- **Q3.** *What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?*
  - **Answer:** The maximum daily hotel lodging reimbursement cap is $350 USD per night (excluding local occupancy taxes) for Tier-1 international cities.
  - **Sources:** `p27_c0 (Page 27)`

- **Q4.** *How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?*
  - **Answer:** Full-time NovaPay employees are entitled to 6 weeks of 100% paid paternity leave, which must be taken within 6 months (26 weeks) of the date of birth or adoption placement.
  - **Sources:** `p39_c0 (Page 39)`

- **Q5.** *What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?*
  - **Answer:** `[not found]`
  - **Sources:** `[]`

### Expected vs. Actual Comparison

| ID | Expected Answer | Actual Generated Answer | Source | Match |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | 12-month cliff, 25% vests at the cliff, 4 years (48 months) total, remaining 75% in equal quarterly installments over 12 quarters. (Page 11) | All Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters. | `p11_c0 (Page 11)` | Yes |
| **Q2** | `[not found]` | `[not found]` | `[]` | Yes |
| **Q3** | USD 350 per night, excluding local occupancy taxes; higher needs prior VP Finance approval. (Page 27) | The maximum daily hotel lodging reimbursement cap is $350 USD per night (excluding local occupancy taxes) for Tier-1 international cities. | `p27_c0 (Page 27)` | Yes |
| **Q4** | 6 weeks (30 working days), 100% paid, within 6 months (26 weeks) of birth or adoption placement. (Page 39) | Full-time NovaPay employees are entitled to 6 weeks of 100% paid paternity leave, which must be taken within 6 months (26 weeks) of the date of birth or adoption placement. | `p39_c0 (Page 39)` | Yes |
| **Q5** | `[not found]` | `[not found]` | `[]` | Yes |

## Screenshot

![Project Execution Output](screenshots/output.png)
