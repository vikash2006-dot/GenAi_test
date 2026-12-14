# AeroVantage X9 RAG Technical Assistant

A Retrieval-Augmented Generation (RAG) assistant that answers technical questions about the **AeroVantage X9 industrial hexacopter**, using only the 50-page maintenance manual `aerovantage_x9_drone_manual_50p.pdf`. It covers technical specifications, hardware components, diagnostic indicators, operating conditions and troubleshooting.

Every answer is **grounded in the PDF** and comes with its **page number and chunk ID**. If the manual does not contain the answer, the system returns exactly **`[not found]`**.

```python
from rag import answer

answer("What is the maximum sustained wind speed at which the X9 is certified to operate safely?")
# {'answer': '38 knots (equivalent to 70 km/h or 19.5 m/s)', 'sources': ['page 44 (chunk p44-c2)']}

answer("Who is the current Chief Executive Officer of DJI Innovations?")
# {'answer': '[not found]', 'sources': []}
```

**Result: 5 / 5 assessment questions answered correctly** (see [Assessment results](#assessment-results)).

---

## 1. RAG architecture and workflow

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (run once: python main.py ingest)"]
        A[PDF<br/>50 pages] --> B[Load + clean<br/>pypdf]
        B --> C[Chunk per page<br/>700 chars, 120 overlap]
        C --> D[Embed chunks<br/>Gemini / local MiniLM]
        D --> E[(ChromaDB<br/>persisted in ./chroma_db)]
    end
    subgraph Query["Question answering: answer(question)"]
        Q[Question] --> R1[Dense search<br/>ChromaDB top 10]
        Q --> R2[Keyword search<br/>BM25 top 10]
        E -.-> R1
        E -.-> R2
        R1 --> F[Reciprocal Rank Fusion<br/>top 5 chunks]
        R2 --> F
        F --> G[LLM with strict prompt<br/>JSON: found / answer / sources]
        G --> V{Grounding checks}
        V -- supported --> OK["answer + page/chunk sources"]
        V -- not supported --> NF["[not found]"]
    end
```

| Step | File | What happens |
|---|---|---|
| 1. PDF ingestion | `ingest.py` | `pypdf` reads all 50 pages; repeated headers/footers are removed; every page keeps its 1-based page number |
| 2. Chunking | `ingest.py` | `RecursiveCharacterTextSplitter`, **700 chars, 120 overlap**, split per page so each chunk knows its page |
| 3. Embeddings | `embeddings.py` | Gemini `gemini-embedding-001`, or Chroma's local `all-MiniLM-L6-v2` (offline) |
| 4. Vector DB | `ingest.py` | **ChromaDB** persisted to `./chroma_db` (cosine distance) |
| 5. Retrieval | `retriever.py` | **Hybrid**: Chroma vector search + BM25 keyword search, merged with Reciprocal Rank Fusion |
| 6. Generation | `rag.py` | LLM (Gemini `gemini-2.5-flash` or Ollama `llama3.2`), temperature 0, strict grounding prompt |
| 7. Grounding checks | `rag.py` | Source check, number check, verbatim check / LLM-as-a-judge → otherwise `[not found]` |

### 1.1 PDF ingestion
`load_pages()` reads the PDF with `pypdf` and returns one LangChain `Document` per page, with metadata `{"page": n, "source": "<file>.pdf"}`. Three lines are printed on **every** page: the running header, "Document Page n of 50", and the confidentiality footer. They are stripped with regular expressions because they add no information and make all pages look alike to the retriever. Words split across lines with a hyphen are re-joined.

### 1.2 Text chunking
`chunk_pages()` splits **each page on its own**, so every chunk keeps exactly one page number:

* `chunk_size = 700` characters, `chunk_overlap = 120` characters (about 17%). The overlap means a sentence cut at a chunk boundary still appears whole in one of the two chunks.
* Separators are tried in order: `"\nSECTION "`, `"\nCHAPTER "`, paragraph, line, sentence, word. A technical section such as *SECTION 6.4: 6S LIPO BATTERY VOLTAGE CUTOFF* therefore stays in one chunk with its heading.
* Each chunk gets a stable ID `p<page>-c<n>`, e.g. `p29-c2` = page 29, 2nd chunk.
* Result: **50 pages → 128 chunks**, about 550 characters on average.

### 1.3 Embedding generation
`embeddings.py` returns a LangChain `Embeddings` object:

| `EMBEDDING_PROVIDER` | Model | Notes |
|---|---|---|
| `gemini` | `models/gemini-embedding-001` | Needs `GEMINI_API_KEY` |
| `local` | ChromaDB's built-in `all-MiniLM-L6-v2` (ONNX, 384 dimensions) | Free and offline; downloaded once by chromadb |

### 1.4 ChromaDB implementation and persistence
* `langchain_chroma.Chroma` with `persist_directory="./chroma_db"` and cosine distance.
* One collection per embedding model (`aerovantage_x9_gemini` / `aerovantage_x9_local`), so vectors from different models are never mixed.
* Each chunk's metadata stores the PDF's SHA-256 hash. Running `ingest` again checks the hash and **reuses the stored vectors** without re-embedding:
  `Vector store already built (128 chunks) - reusing it. Use --rebuild to re-embed.`
* At question time, `retriever.py` only **opens** the collection. The BM25 keyword index is rebuilt from the chunk text stored in Chroma, so no embeddings are generated for the documents again.

### 1.5 Retrieval: why hybrid?
47 of the 50 pages are near-identical procedural text; only a few pages hold the real technical tables. Vector search alone can rank similar-sounding filler pages highly. **BM25** matches exact terms such as *amber*, *Return-to-Home* or *wind*, and numbers ("three" is normalised to "3"). The two ranked lists are merged with **Reciprocal Rank Fusion** (`score = Σ 1/(60 + rank)`), and the top 5 chunks go to the LLM. For Q1, Q3 and Q4 the correct chunk is ranked **#1**.

### 1.6 Strict grounding and `[not found]`
1. **Prompt**: only the given context may be used. If the answer is not explicitly stated, the model must reply `[not found]`, including for questions about other companies or uses the manual never mentions; it must not answer "no" just because something is missing. It returns JSON `{"found", "answer", "sources"}`.
2. **Source check**: cited chunk IDs must be among the retrieved chunks **and** must contain the answer's words. If the model cites the wrong neighbouring chunk, the retrieved chunk that really contains the answer is used.
3. **Number check**: every number in the answer (3.45, 38, 70 …) must appear in the source text.
4. **Verification**: an answer copied (almost) word for word from the manual is accepted. A paraphrased or yes/no answer must also pass an **LLM-as-a-judge** check ("Is this explicitly supported by the context? YES/NO").

Any failure returns exactly `{"answer": "[not found]", "sources": []}`.

---

## 2. Project structure

```
rag-pdf-project/
├── data/              # put aerovantage_x9_drone_manual_50p.pdf here (not committed)
├── config.py          # settings, read from .env (no hard-coded keys)
├── ingest.py          # PDF -> clean -> chunk -> embed -> ChromaDB
├── embeddings.py      # Gemini or local embedding model
├── retriever.py       # hybrid retrieval: Chroma + BM25 + RRF
├── rag.py             # answer(question) -> {"answer", "sources"}
├── main.py            # CLI: setup | ingest | ask | chat | eval
├── questions.json     # Q1-Q5 with expected answers
├── results/           # answers.json, answers.md, eval_output.txt (generated)
├── screenshots/       # execution output
├── chroma_db/         # persisted vector database (generated, not committed)
├── .env.example       # template for your .env
└── requirements.txt
```

---

## 3. Setup and run

**Get the PDF first.** The manual is marked *"Confidential Assessment Corpus - Do Not Distribute"*, so it is not committed to this public repository. Download `aerovantage_x9_drone_manual_50p.pdf` from the [assignment link](https://drive.google.com/file/d/1APrVHc0LHmBWpsISqyEj5KWQtJgPNwp7/view) and put it in `data/`. The `chroma_db/` folder is built from the PDF on your machine by `python main.py ingest`; it is git-ignored for the same reason.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Add your Gemini API key (option A, recommended)
Either run the guided setup, which asks for the key with hidden input and writes it to `.env`:

```bash
python main.py setup
```

or copy the template and edit it:

```bash
cp .env.example .env               # then set GEMINI_API_KEY=...
```

When `GEMINI_API_KEY` is set, Gemini is used automatically for both the LLM and embeddings. `.env` is in `.gitignore`, so the key is never committed.

### Run offline without a key (option B)
Install [Ollama](https://ollama.com), then `ollama pull llama3.2`. Leave `GEMINI_API_KEY` empty. The project then uses Ollama for answers and Chroma's local model for embeddings.

### Commands

```bash
python main.py ingest                 # build ChromaDB once (reused on later runs)
python main.py ingest --rebuild       # force re-embedding
python main.py eval                   # run Q1-Q5, compare with expected answers
python main.py ask "What does a solid green LED mean?"
python main.py ask --json "..."       # print the raw answer() dict
python main.py chat                   # interactive chat
```

---

## 4. Assessment results

Run command: `python main.py eval`. Configuration: LLM `ollama (llama3.2)`, embeddings `local (all-MiniLM-L6-v2)`, ChromaDB. **Score: 5/5.** The same 5/5 result was reproduced on three further runs.

### Assessment questions
1. **Q1.** What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?
2. **Q2.** Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres?
3. **Q3.** At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing?
4. **Q4.** What is the maximum sustained wind speed at which the X9 is certified to operate safely?
5. **Q5.** Who is the current Chief Executive Officer of DJI Innovations?

### Generated answers with source references

| # | Generated answer (`answer["answer"]`) | Sources (`answer["sources"]`) |
|---|---|---|
| Q1 | A Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (Error Code ERR_IMU_MAG_07). Do not arm motors; relocate the aircraft at least 15 meters away from steel structures and run 6-axis compass calibration. | page 12 (chunk p12-c2) |
| Q2 | `[not found]` | – |
| Q3 | 3.45 Volts | page 29 (chunk p29-c2) |
| Q4 | 38 knots (equivalent to 70 km/h or 19.5 m/s) | page 44 (chunk p44-c2) |
| Q5 | `[not found]` | – |

### Expected vs. actual

| # | Expected answer (from the manual) | Actual generated answer | Match |
|---|---|---|---|
| Q1 | Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout, error code ERR_IMU_MAG_07 (page 12, Section 3.2) | Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (ERR_IMU_MAG_07), plus the corrective action, page 12 | ✅ |
| Q2 | `[not found]`: the manual never mentions underwater operation, sonar or submersion depth | `[not found]` | ✅ |
| Q3 | 3.45 V per cell, Stage 2 Forced Emergency RTH (page 29, Section 6.4) | 3.45 Volts, page 29 | ✅ |
| Q4 | 38 knots (70 km/h / 19.5 m/s) (page 44, Section 9.3) | 38 knots (70 km/h or 19.5 m/s), page 44 | ✅ |
| Q5 | `[not found]`: DJI is not mentioned anywhere in the manual (outside knowledge must not be used) | `[not found]` | ✅ |

Q2 and Q5 test strict grounding. A general-purpose chatbot would answer "No, it's an aerial drone" or name a CEO from its training data. This system returns `[not found]` because neither fact is in the PDF.

The full machine-readable output is saved in `results/answers.json` and `results/answers.md`.

### Screenshot of the execution output

![python main.py eval output](screenshots/eval_output.png)

### Extra robustness checks (not graded)

| Question | Output |
|---|---|
| What error code does the X9 show for a compass interference lockout? | ERR_IMU_MAG_07 (page 12) |
| What is the battery capacity of the X9? | 22,000 mAh (page 29) |
| At what per-cell voltage does critical auto-land happen? | 3.30 Volts (page 29) |
| What does a solid green LED mean? | RTK-GPS 3D Fix locked, ready for takeoff. (page 12) |
| Is the X9 waterproof? / Can it fly in rain? / Price? / Max altitude? | `[not found]` |
| What is the capital of France? | `[not found]` |

---

## 5. Portal submission (Q1–Q5 outputs)

**Project name:** AeroVantage X9 RAG Technical Assistant

```
Q1: A Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (Error Code ERR_IMU_MAG_07). Do not arm motors; relocate the aircraft at least 15 meters away from steel structures and run 6-axis compass calibration. [Source: page 12, chunk p12-c2]
Q2: [not found]
Q3: 3.45 Volts [Source: page 29, chunk p29-c2]
Q4: 38 knots (equivalent to 70 km/h or 19.5 m/s) [Source: page 44, chunk p44-c2]
Q5: [not found]
```

---

## 6. Requirement checklist

| # | Requirement | Where |
|---|---|---|
| 1 | PDF ingestion | `ingest.py` → `load_pages()` |
| 2 | Chunking with overlap | `ingest.py` → `chunk_pages()` (700 / 120) |
| 3 | Embedding generation | `embeddings.py` |
| 4 | ChromaDB local vector DB | `ingest.py`, `retriever.py` |
| 5 | RAG retrieval | `retriever.py` → `HybridRetriever.retrieve()` |
| 6 | Strict grounding | `rag.py` prompt + verification |
| 7 | Source page / chunk ID with every answer | `answer()["sources"]` |
| 8 | Exactly `[not found]` | `rag.py` → `not_found()` |
| 9 | Secrets in `.env` | `config.py`, `.env.example`, `python main.py setup` |
| 10 | Persistent ChromaDB, no re-embedding | `./chroma_db` + PDF hash check |
| – | `answer(question: str) -> dict` | `rag.py` |
