from collections import defaultdict
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings

# ──────────────────────────────────────────────────────────────────
# 1. Setup Local Ollama Embeddings, LLM & Existing ChromaDB Store
# ──────────────────────────────────────────────────────────────────
PERSISTENT_DIR = "db/chroma_ollama"
COLLECTION_NAME = "rag_documents"

embedding_model = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="qwen2.5:3b", temperature=0)

db = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=PERSISTENT_DIR,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"},
)

# ──────────────────────────────────────────────────────────────────
# 2. Build Dense Vector Retriever (MMR) & Sparse BM25 Retriever
#    (Adapted from 9_retrieval_methods.py & 12_hybrid_search.ipynb)
# ──────────────────────────────────────────────────────────────────
vector_retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 12,
        "lambda_mult": 0.6,
    },
)

# Load existing chunks from ChromaDB so BM25 works with zero re-ingestion
stored = db.get(include=["documents", "metadatas"])
all_documents = [
    Document(page_content=text, metadata=meta or {})
    for text, meta in zip(stored["documents"], stored["metadatas"])
    if text
]
bm25_retriever = BM25Retriever.from_documents(all_documents)
bm25_retriever.k = 5

chat_history = []


# ──────────────────────────────────────────────────────────────────
# 3. History-Aware Follow-Up Reformulation (from 3_history_aware)
# ──────────────────────────────────────────────────────────────────
def reformulate_with_history(user_question: str) -> str:
    """Rewrite follow-up questions into standalone search queries using chat history."""
    if not chat_history:
        return user_question

    messages = [
        SystemMessage(
            content=(
                "Given the chat history and the latest user question, rewrite the latest question "
                "into a single standalone search query that can be understood without the chat history. "
                "Do NOT answer the question. Output ONLY the rewritten standalone question and nothing else."
            )
        ),
        *chat_history[-6:],
        HumanMessage(content=f"Latest question: {user_question}"),
    ]
    rewritten = llm.invoke(messages).content.strip().strip('"')
    return rewritten if rewritten else user_question


# ──────────────────────────────────────────────────────────────────
# 4. Multi-Query Expansion (Adapted from 10_multi_query_retrieval.py)
# ──────────────────────────────────────────────────────────────────
def generate_query_variations(original_query: str) -> list[str]:
    """Generate 3 alternative query variations using local Ollama qwen2.5:3b."""
    prompt = f"""Generate 3 different search query variations of this question to help retrieve relevant documents:

Original query: {original_query}

Rules:
- Output ONLY the 3 alternative queries, one per line.
- Do not include numbering, bullet points, or any introductory text."""

    response = llm.invoke([
        SystemMessage(content="You generate concise alternative search queries for document retrieval."),
        HumanMessage(content=prompt),
    ])

    variations = []
    for line in response.content.splitlines():
        cleaned = line.strip().lstrip("0123456789.-)* ").strip('"')
        if cleaned and cleaned.lower() != original_query.lower():
            variations.append(cleaned)

    # Always keep the original standalone query + up to 2 generated variations (3 total)
    return [original_query] + variations[:2]


# ──────────────────────────────────────────────────────────────────
# 5. Reciprocal Rank Fusion (Adapted from 11_reciprocal_rank_fusion.py)
# ──────────────────────────────────────────────────────────────────
def reciprocal_rank_fusion(chunk_lists: list[list[Document]], k: int = 60, verbose: bool = False):
    """Merge ranked document lists from multiple retrievers/queries using RRF."""
    rrf_scores = defaultdict(float)
    all_unique_chunks = {}

    for query_idx, chunks in enumerate(chunk_lists, 1):
        for position, chunk in enumerate(chunks, 1):
            chunk_content = chunk.page_content
            all_unique_chunks[chunk_content] = chunk
            position_score = 1.0 / (k + position)
            rrf_scores[chunk_content] += position_score

            if verbose:
                src = chunk.metadata.get("source", "Unknown")
                print(f"  List {query_idx} Pos {position} [{src}]: +{position_score:.4f} (total: {rrf_scores[chunk_content]:.4f})")

    sorted_chunks = sorted(
        [(all_unique_chunks[content], score) for content, score in rrf_scores.items()],
        key=lambda x: x[1],
        reverse=True,
    )
    return sorted_chunks


# ──────────────────────────────────────────────────────────────────
# 6. Combined Hybrid (Vector MMR + BM25) + Multi-Query Retrieval
# ──────────────────────────────────────────────────────────────────
def hybrid_multi_query_search(standalone_query: str, top_k: int = 5) -> list[tuple[Document, float]]:
    """Run dense MMR vector search + sparse BM25 search across query variations and fuse via RRF."""
    query_variations = generate_query_variations(standalone_query)
    print("Generated Query Variations:")
    for i, q in enumerate(query_variations, 1):
        print(f"  {i}. {q}")

    all_retrieval_results = []
    for q in query_variations:
        # Dense semantic retrieval (Chroma MMR)
        all_retrieval_results.append(vector_retriever.invoke(q))
        # Sparse keyword retrieval (BM25)
        all_retrieval_results.append(bm25_retriever.invoke(q))

    fused_results = reciprocal_rank_fusion(all_retrieval_results, k=60, verbose=False)
    return fused_results[:top_k]


# ──────────────────────────────────────────────────────────────────
# 7. Grounded Answer Generation Loop
# ──────────────────────────────────────────────────────────────────
def ask_question(user_question: str) -> str:
    print(f"\n--- You asked: {user_question} ---")

    # Step 1: Reformulate follow-up if conversation history exists
    standalone_query = reformulate_with_history(user_question)
    if standalone_query != user_question:
        print(f"History-Aware Query: {standalone_query}")

    # Step 2: Hybrid + Multi-Query + RRF Retrieval
    fused_docs = hybrid_multi_query_search(standalone_query, top_k=5)

    print(f"\nTop {len(fused_docs)} Fused Chunks (Vector MMR + BM25 + RRF):")
    for rank, (doc, rrf_score) in enumerate(fused_docs, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        preview = doc.page_content.replace("\n", " ")[:95]
        print(f"  [{rank}] (RRF: {rrf_score:.4f}) {source} (Page {page}): {preview}...")

    # Step 3: Build grounded context with source filenames
    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')} (Page: {doc.metadata.get('page', 'N/A')})\n"
        f"Content: {doc.page_content}"
        for doc, _ in fused_docs
    )

    combined_input = f"""Based on the following retrieved context, answer the user's question.

Rules:
1. Answer using only the provided context.
2. Give a clear, direct answer.
3. Do not invent facts or add unsupported information.
4. If the context does not contain the answer, say: "I could not find enough information in the documents."
5. Mention the source filename when possible.

Context:
{context}

Question:
{user_question}

Answer:"""

    # Step 4: Generate grounded response via local Ollama qwen2.5:3b
    messages = [
        SystemMessage(content="You are a strict enterprise RAG assistant that answers only from retrieved documents."),
        *chat_history[-6:],
        HumanMessage(content=combined_input),
    ]

    response = llm.invoke(messages)
    answer = response.content.strip()

    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    print(f"\nAnswer:\n{answer}")
    return answer


def start_chat():
    print("=== Hybrid + Multi-Query + RRF Enterprise RAG Chatbot (Local Ollama) ===")
    print(f"Loaded {len(all_documents)} chunks into Hybrid Index (Chroma MMR + BM25).")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        question = input("Your question: ").strip()
        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        ask_question(question)


if __name__ == "__main__":
    start_chat()