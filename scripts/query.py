"""
Query Script - Ask questions against indexed documents

This script:
1. Loads indexed chunks and embeddings
2. Performs hybrid search (BM25 + semantic)
3. Generates answer using LLM (or demo mode)

Usage:
    python scripts/query.py "What is linear programming?"
    python scripts/query.py "What is Section 54?" --collection legal_docs
    python scripts/query.py --interactive  # Interactive mode
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Load environment variables from .env
load_dotenv(project_root / ".env")

from src.pipeline.embeddings import EmbeddingModel, EmbeddingConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SimpleRAG:
    """Simple RAG system for testing"""

    def __init__(self, collection_name: str = "documents"):
        self.collection_name = collection_name
        self.chunks = []
        self.embeddings = None
        self.embed_model = None
        self.bm25_index = None
        self.llm = None

    def load(self):
        """Load indexed data"""
        indices_dir = Path("./data/indices")

        # Load chunks
        chunks_file = indices_dir / f"{self.collection_name}_chunks.json"
        if not chunks_file.exists():
            raise FileNotFoundError(
                f"No indexed data found for '{self.collection_name}'.\n"
                f"Run: python scripts/ingest.py --file your_document.pdf --collection {self.collection_name}"
            )

        with open(chunks_file, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        logger.info(f"Loaded {len(self.chunks)} chunks from {chunks_file}")

        # Load embeddings
        embeddings_file = indices_dir / f"{self.collection_name}_embeddings.npy"
        if embeddings_file.exists():
            self.embeddings = np.load(embeddings_file)
            logger.info(f"Loaded embeddings: shape={self.embeddings.shape}")

        # Initialize embedding model (same as used for indexing)
        self.embed_model = EmbeddingModel(EmbeddingConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        ))

        # Build BM25 index (directly using rank_bm25)
        from rank_bm25 import BM25Okapi
        import re

        def tokenize(text):
            return re.findall(r'\b\w+\b', text.lower())

        texts = [c["content"] for c in self.chunks]
        tokenized = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)
        self.tokenize = tokenize
        logger.info("Built BM25 index")

        # Try to load LLM
        try:
            from src.llm import get_llm_provider
            self.llm = get_llm_provider()
            logger.info("LLM provider loaded")
        except Exception as e:
            logger.warning(f"LLM not available: {e}")
            self.llm = None

    def search(self, query: str, top_k: int = 5) -> list:
        """Hybrid search: BM25 + Semantic"""
        results = []

        # BM25 search
        query_tokens = self.tokenize(query)
        bm25_raw_scores = self.bm25.get_scores(query_tokens)
        # Get top indices with scores
        bm25_indices = sorted(range(len(bm25_raw_scores)),
                             key=lambda i: bm25_raw_scores[i], reverse=True)[:top_k * 2]
        bm25_scores = [(i, bm25_raw_scores[i]) for i in bm25_indices]

        # Semantic search
        query_embedding = self.embed_model.embed(query)
        semantic_scores = []
        for i, chunk_emb in enumerate(self.embeddings):
            # Cosine similarity
            score = np.dot(query_embedding, chunk_emb) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(chunk_emb)
            )
            semantic_scores.append((i, score))
        semantic_scores.sort(key=lambda x: x[1], reverse=True)
        semantic_top = semantic_scores[:top_k * 2]

        # Combine scores (RRF-style)
        combined = {}
        for rank, (idx, score) in enumerate(bm25_scores):
            if idx not in combined:
                combined[idx] = {"bm25": 0, "semantic": 0}
            combined[idx]["bm25"] = 1 / (rank + 60)  # RRF constant = 60

        for rank, (idx, score) in enumerate(semantic_top):
            if idx not in combined:
                combined[idx] = {"bm25": 0, "semantic": 0}
            combined[idx]["semantic"] = 1 / (rank + 60)

        # Sort by combined score
        ranked = [
            (idx, scores["bm25"] + scores["semantic"], scores)
            for idx, scores in combined.items()
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)

        # Get top results
        for idx, score, scores in ranked[:top_k]:
            chunk = self.chunks[idx]
            results.append({
                "content": chunk["content"],
                "source": chunk["metadata"].get("source", "unknown"),
                "pages": chunk["metadata"].get("pages", []),
                "score": score,
                "bm25_score": scores["bm25"],
                "semantic_score": scores["semantic"]
            })

        return results

    def answer(self, query: str, top_k: int = 5) -> str:
        """Search and generate answer"""
        # Search for relevant chunks
        results = self.search(query, top_k=top_k)

        if not results:
            return "No relevant information found."

        # Build context
        context = "\n\n".join([
            f"[Source: {r['source']}, Pages: {r['pages']}]\n{r['content']}"
            for r in results
        ])

        # Generate answer
        if self.llm:
            prompt = f"""Based on the following context, answer the question.
If the answer is not in the context, say "I don't have enough information to answer this."

Context:
{context}

Question: {query}

Answer:"""
            try:
                response = self.llm.generate(prompt)
                return response
            except Exception as e:
                logger.error(f"LLM generation failed: {e}")

        # Demo mode (no LLM)
        import os
        model = os.getenv("LOCAL_LLM_MODEL", "mistral:7b")
        return f"""[Demo Mode - LLM not available]

Found {len(results)} relevant passages:

{chr(10).join([f"{i+1}. [{r['source']}] (score: {r['score']:.3f}){chr(10)}   {r['content'][:200]}..." for i, r in enumerate(results[:3])])}

To get full answers, start Ollama:
  ollama serve
  ollama pull {model}
"""


def main():
    parser = argparse.ArgumentParser(description="Query RAG system")
    parser.add_argument("query", nargs="?", help="Question to ask")
    parser.add_argument("--collection", "-c", default="documents", help="Collection name")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Number of results")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--search-only", "-s", action="store_true", help="Search only, no answer")

    args = parser.parse_args()

    # Initialize RAG
    rag = SimpleRAG(collection_name=args.collection)

    try:
        rag.load()
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        sys.exit(1)

    if args.interactive:
        print("\n" + "="*60)
        print("RAG Chatbot - Interactive Mode")
        print(f"Collection: {args.collection}")
        print("Type 'quit' to exit")
        print("="*60 + "\n")

        while True:
            try:
                query = input("You: ").strip()
                if not query:
                    continue
                if query.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break

                if args.search_only:
                    results = rag.search(query, top_k=args.top_k)
                    print(f"\nFound {len(results)} results:\n")
                    for i, r in enumerate(results, 1):
                        print(f"{i}. [{r['source']}] (score: {r['score']:.3f})")
                        print(f"   {r['content'][:150]}...")
                        print()
                else:
                    answer = rag.answer(query, top_k=args.top_k)
                    print(f"\nAssistant:\n{answer}\n")

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
    else:
        if not args.query:
            parser.error("Query is required (or use --interactive)")

        if args.search_only:
            results = rag.search(args.query, top_k=args.top_k)
            print(f"\nSearch Results for: {args.query}\n")
            print("-" * 50)
            for i, r in enumerate(results, 1):
                print(f"\n{i}. [{r['source']}] Score: {r['score']:.4f}")
                print(f"   BM25: {r['bm25_score']:.4f} | Semantic: {r['semantic_score']:.4f}")
                print(f"   Pages: {r['pages']}")
                print(f"   {r['content'][:200]}...")
        else:
            answer = rag.answer(args.query, top_k=args.top_k)
            print(f"\nQuestion: {args.query}\n")
            print("-" * 50)
            print(f"\n{answer}")


if __name__ == "__main__":
    main()
