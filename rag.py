"""
Step 3 of the RAG pipeline: answer a question strictly from retrieved chunks.

    from rag import answer
    answer("What is the maximum sustained wind speed ...?")
    # -> {"answer": "...", "sources": ["page 44 (chunk p44-c2)"]}

Grounding is enforced in three layers:
  1. The prompt allows ONLY the supplied context and forces the exact
     string "[not found]" when the answer is not stated there.
  2. Sources must be retrieved chunks that really contain the answer's words;
     an answer that no retrieved chunk supports is rejected.
  3. Verification: every number in the answer must appear in the source text.
     An answer copied (almost) word for word from a chunk is accepted; any
     paraphrased answer must also pass an LLM-as-a-judge check.
Anything that fails a layer becomes exactly "[not found]".
"""

import json
import re
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config
from retriever import get_retriever, tokenize

NOT_FOUND = config.NOT_FOUND

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """You are the AeroVantage X9 technical assistant. You answer questions using ONLY
the CONTEXT chunks below, which come from the AeroVantage X9 maintenance manual.

Rules:
1. Use only facts that are explicitly written in the CONTEXT. Never use outside
   knowledge, never guess, never infer capabilities the manual does not state.
2. If the CONTEXT does not explicitly contain the answer, the answer is "{not_found}".
   This includes questions about other companies, people, products, or uses the
   manual never mentions. Do NOT answer "no" just because something is not mentioned.
3. Copy numbers, units, error codes and names exactly as written in the CONTEXT.
4. Keep the answer short (1-2 sentences) and list the chunk IDs you used.

Reply with ONLY this JSON object, nothing else:
{{"found": true or false, "answer": "<answer, or {not_found}>", "sources": ["<chunk id such as p07-c2>", ...]}}"""),
    ("user", "CONTEXT:\n{context}\n\nQUESTION: {question}"),
])

VERIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """You are a strict fact checker. Decide whether the ANSWER is fully and explicitly
supported by the CONTEXT and actually answers the QUESTION. Outside knowledge does
not count: if the CONTEXT does not state it, it is NOT supported.
Reply with exactly one word: YES or NO."""),
    ("user", "CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER: {answer}"),
])


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    config.validate()
    if config.LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=config.GEMINI_CHAT_MODEL,
            google_api_key=config.GEMINI_API_KEY,
            temperature=0,
        )
    from langchain_ollama import ChatOllama

    return ChatOllama(model=config.OLLAMA_CHAT_MODEL, base_url=config.OLLAMA_BASE_URL,
                      temperature=0, seed=42)


def format_context(chunks: list[Document]) -> str:
    return "\n\n".join(
        f"[{c.metadata['chunk_id']}] (page {c.metadata['page']})\n{c.page_content}"
        for c in chunks
    )


def parse_json(text: str) -> dict:
    """Read the model's JSON reply, tolerating ```json fences or stray text."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def numbers_are_grounded(answer_text: str, chunks: list[Document]) -> bool:
    """Every number in the answer must appear somewhere in the cited chunks."""
    source_text = " ".join(c.page_content for c in chunks).replace(",", "")
    for number in re.findall(r"\d+(?:\.\d+)?", answer_text.replace(",", "")):
        if not re.search(rf"(?<![\d.]){re.escape(number)}(?![\d])", source_text):
            return False
    return True


def coverage(answer_text: str, chunks: list[Document]) -> float:
    """Share of the answer's words that appear in the given chunks (0.0 - 1.0)."""
    answer_tokens = set(tokenize(answer_text.replace(",", "")))
    if not answer_tokens:
        return 0.0
    chunk_tokens = set(tokenize(" ".join(c.page_content for c in chunks).replace(",", "")))
    return len(answer_tokens & chunk_tokens) / len(answer_tokens)


def supporting_chunks(answer_text: str, chunks: list[Document],
                      min_coverage: float = 0.6) -> list[Document]:
    """Chunks that contain most of the answer's words, best match first."""
    scored = []
    for chunk in chunks:
        if (score := coverage(answer_text, [chunk])) >= min_coverage:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in scored if numbers_are_grounded(answer_text, [chunk])] \
        or [chunk for _, chunk in scored]


def is_supported(question: str, answer_text: str, chunks: list[Document],
                 extractive_threshold: float = 0.9) -> bool:
    if not numbers_are_grounded(answer_text, chunks):
        return False
    # Copied (almost) verbatim from the manual -> grounded by construction.
    # Yes/no-style or one-word answers never take this shortcut: words like
    # "no" or "not" appear in the manual's filler text and prove nothing.
    tokens = tokenize(answer_text)
    is_yes_no = bool(tokens) and tokens[0] in {"yes", "no", "not", "cannot", "never"}
    has_substance = len(tokens) >= 2 or bool(re.search(r"\d", answer_text))
    if (not is_yes_no and has_substance
            and coverage(answer_text, chunks) >= extractive_threshold):
        return True
    # Paraphrased answer -> ask a strict LLM judge.
    verdict = (VERIFY_PROMPT | get_llm() | StrOutputParser()).invoke({
        "context": format_context(chunks), "question": question, "answer": answer_text,
    })
    return verdict.strip().upper().startswith("YES")


def not_found() -> dict:
    return {"answer": NOT_FOUND, "sources": []}


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    question = (question or "").strip()
    if not question:
        return not_found()

    chunks = get_retriever().retrieve(question)            # 1. Retrieve
    if not chunks:
        return not_found()

    chain = ANSWER_PROMPT | get_llm() | StrOutputParser()    # 2. Generate
    reply = parse_json(chain.invoke({
        "context": format_context(chunks), "question": question, "not_found": NOT_FOUND,
    }))

    answer_text = str(reply.get("answer", "")).strip()
    if (not reply.get("found") or not answer_text
            or NOT_FOUND.strip("[]").lower() in answer_text.lower()):
        return not_found()

    # 3. Sources: keep the model's citations only if they were retrieved AND
    #    actually contain the answer; otherwise use the retrieved chunks that do.
    #    (Small models sometimes cite the neighbouring chunk by mistake.)
    by_id = {c.metadata["chunk_id"]: c for c in chunks}
    cited_ids = re.findall(r"p\d+-c\d+", " ".join(map(str, reply.get("sources", []))))
    cited = [by_id[i] for i in dict.fromkeys(cited_ids) if i in by_id]
    cited = supporting_chunks(answer_text, cited) or supporting_chunks(answer_text, chunks)
    if not cited:
        return not_found()

    if not is_supported(question, answer_text, cited):     # 4. Verify grounding
        return not_found()

    return {
        "answer": answer_text,
        "sources": [f"page {c.metadata['page']} (chunk {c.metadata['chunk_id']})" for c in cited],
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(answer(" ".join(sys.argv[1:]) or input("Question: ")), indent=2))
