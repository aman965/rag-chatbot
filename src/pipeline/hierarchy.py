"""
Hierarchical Indexing and RAPTOR Implementation

This module implements:
1. Hierarchical node structure with parent-child relationships
2. RAPTOR-style bottom-up summarization
3. Clustering for unstructured documents
4. Multi-scale retrieval across all hierarchy levels

Reference: PDF3_Hierarchical_Indexing_RAPTOR.pdf
"""

import logging
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum
import numpy as np

from .chunking import Chunk, ChunkMetadata

logger = logging.getLogger(__name__)


class DocumentType(Enum):
    """Document structure type."""
    STRUCTURED = "structured"  # Has clear chapters/sections
    SEMI_STRUCTURED = "semi_structured"  # Has headings but irregular
    UNSTRUCTURED = "unstructured"  # No clear structure


@dataclass
class HierarchyNode:
    """
    A node in the hierarchical document tree.

    Each node contains:
    - Identity: node_id, parent_id, children_ids
    - Content: text, title
    - Summary: LLM-generated semantic description
    - Metadata: structural information
    - Embedding: vector for similarity search
    - Level: depth in hierarchy (0 = root)
    """
    node_id: str
    text: str
    title: str = ""
    summary: str = ""
    level: int = 0
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None

    # Metadata for filtering and navigation
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Original chunk reference (for leaf nodes)
    source_chunk_id: Optional[str] = None

    @property
    def is_leaf(self) -> bool:
        """Check if this is a leaf node (no children)."""
        return len(self.children_ids) == 0

    @property
    def hierarchy_path(self) -> str:
        """Get the hierarchy path from metadata."""
        return self.metadata.get("hierarchy_path", self.title)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "node_id": self.node_id,
            "text": self.text,
            "title": self.title,
            "summary": self.summary,
            "level": self.level,
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
            "embedding": self.embedding,
            "metadata": self.metadata,
            "source_chunk_id": self.source_chunk_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HierarchyNode":
        """Create from dictionary."""
        return cls(
            node_id=data["node_id"],
            text=data["text"],
            title=data.get("title", ""),
            summary=data.get("summary", ""),
            level=data.get("level", 0),
            parent_id=data.get("parent_id"),
            children_ids=data.get("children_ids", []),
            embedding=data.get("embedding"),
            metadata=data.get("metadata", {}),
            source_chunk_id=data.get("source_chunk_id"),
        )


@dataclass
class HierarchyConfig:
    """Configuration for hierarchy building."""
    # Clustering settings
    min_cluster_size: int = 3
    max_cluster_size: int = 10
    target_clusters_per_level: int = 7  # sqrt(N/10) rule

    # Summary settings
    leaf_summary_sentences: int = 2
    parent_summary_sentences: int = 3
    chapter_summary_sentences: int = 4

    # Hierarchy depth
    max_depth: int = 4

    # Embedding settings
    embed_summary: bool = True  # Embed summary instead of full text


class HierarchyBuilder:
    """
    Builds hierarchical tree from document chunks.

    Supports two modes:
    1. Structure-based: Uses existing document structure (chapters, sections)
    2. Clustering-based: Groups similar chunks for unstructured docs
    """

    def __init__(self, config: Optional[HierarchyConfig] = None):
        self.config = config or HierarchyConfig()
        self.nodes: Dict[str, HierarchyNode] = {}

    def _generate_node_id(self, *parts: str) -> str:
        """Generate unique node ID from parts."""
        combined = "-".join(str(p) for p in parts)
        return hashlib.md5(combined.encode()).hexdigest()[:12]

    def build_from_chunks(
        self,
        chunks: List[Chunk],
        document_name: str,
        use_structure: bool = True
    ) -> Dict[str, HierarchyNode]:
        """
        Build hierarchy from chunks.

        Args:
            chunks: List of document chunks
            document_name: Name of the document
            use_structure: If True, use chunk metadata structure; else cluster

        Returns:
            Dictionary of node_id -> HierarchyNode
        """
        if not chunks:
            return {}

        self.nodes = {}

        # Create root node for document
        root_id = self._generate_node_id(document_name, "root")
        root = HierarchyNode(
            node_id=root_id,
            text="",  # Will be filled with children summaries
            title=document_name,
            level=0,
            metadata={
                "document_name": document_name,
                "node_type": "root",
                "total_chunks": len(chunks),
            }
        )
        self.nodes[root_id] = root

        if use_structure:
            self._build_from_structure(chunks, root)
        else:
            self._build_from_clustering(chunks, root)

        logger.info(f"Built hierarchy with {len(self.nodes)} nodes")
        return self.nodes

    def _build_from_structure(
        self,
        chunks: List[Chunk],
        root: HierarchyNode
    ) -> None:
        """
        Build hierarchy using document structure from chunk metadata.

        Groups chunks by their structural metadata (chapter, section, etc.)
        """
        # Group chunks by page ranges to create sections
        # This is a simplified approach - can be enhanced with structure detection

        # Create leaf nodes from chunks
        leaf_nodes = []
        for i, chunk in enumerate(chunks):
            node_id = self._generate_node_id(
                root.title,
                chunk.chunk_id,
                str(i)
            )

            # Build title from metadata
            title_parts = []
            if chunk.metadata.page_numbers:
                title_parts.append(f"Pages {chunk.metadata.page_numbers[0]}-{chunk.metadata.page_numbers[-1]}")
            title_parts.append(f"Chunk {chunk.metadata.chunk_index + 1}")

            node = HierarchyNode(
                node_id=node_id,
                text=chunk.content,
                title=" | ".join(title_parts),
                level=self.config.max_depth,  # Leaves are at max depth
                parent_id=None,  # Will be set when grouping
                metadata={
                    "document_name": chunk.metadata.document_name,
                    "document_id": chunk.metadata.document_id,
                    "chunk_index": chunk.metadata.chunk_index,
                    "page_numbers": chunk.metadata.page_numbers,
                    "chunk_type": chunk.metadata.chunk_type,
                    "node_type": "leaf",
                },
                source_chunk_id=chunk.chunk_id,
            )
            leaf_nodes.append(node)
            self.nodes[node_id] = node

        # Group leaves into sections (by page ranges)
        self._group_leaves_into_sections(leaf_nodes, root)

    def _group_leaves_into_sections(
        self,
        leaves: List[HierarchyNode],
        root: HierarchyNode,
        chunks_per_section: int = 10
    ) -> None:
        """Group leaf nodes into intermediate sections."""
        if not leaves:
            return

        # Simple grouping: every N chunks become a section
        sections = []
        for i in range(0, len(leaves), chunks_per_section):
            section_leaves = leaves[i:i + chunks_per_section]

            # Determine page range for section
            all_pages = []
            for leaf in section_leaves:
                pages = leaf.metadata.get("page_numbers", [])
                all_pages.extend(pages)

            page_range = ""
            if all_pages:
                page_range = f"Pages {min(all_pages)}-{max(all_pages)}"

            # Create section node
            section_id = self._generate_node_id(
                root.title,
                "section",
                str(i // chunks_per_section)
            )

            section = HierarchyNode(
                node_id=section_id,
                text="",  # Will be filled with summary
                title=f"Section {i // chunks_per_section + 1} ({page_range})",
                level=root.level + 1,
                parent_id=root.node_id,
                children_ids=[leaf.node_id for leaf in section_leaves],
                metadata={
                    "document_name": root.metadata.get("document_name"),
                    "page_numbers": sorted(set(all_pages)) if all_pages else [],
                    "node_type": "section",
                    "chunk_count": len(section_leaves),
                }
            )

            # Update leaf parent references
            for leaf in section_leaves:
                leaf.parent_id = section_id
                leaf.level = section.level + 1

            sections.append(section)
            self.nodes[section_id] = section

        # Link sections to root
        root.children_ids = [s.node_id for s in sections]

        # If we have many sections, create intermediate chapter level
        if len(sections) > self.config.target_clusters_per_level:
            self._create_chapter_level(sections, root)

    def _create_chapter_level(
        self,
        sections: List[HierarchyNode],
        root: HierarchyNode,
        sections_per_chapter: int = 5
    ) -> None:
        """Create chapter level between root and sections."""
        chapters = []

        for i in range(0, len(sections), sections_per_chapter):
            chapter_sections = sections[i:i + sections_per_chapter]

            # Get page range
            all_pages = []
            for section in chapter_sections:
                all_pages.extend(section.metadata.get("page_numbers", []))

            page_range = ""
            if all_pages:
                page_range = f"Pages {min(all_pages)}-{max(all_pages)}"

            chapter_id = self._generate_node_id(
                root.title,
                "chapter",
                str(i // sections_per_chapter)
            )

            chapter = HierarchyNode(
                node_id=chapter_id,
                text="",
                title=f"Chapter {i // sections_per_chapter + 1} ({page_range})",
                level=root.level + 1,
                parent_id=root.node_id,
                children_ids=[s.node_id for s in chapter_sections],
                metadata={
                    "document_name": root.metadata.get("document_name"),
                    "page_numbers": sorted(set(all_pages)) if all_pages else [],
                    "node_type": "chapter",
                    "section_count": len(chapter_sections),
                }
            )

            # Update section parents
            for section in chapter_sections:
                section.parent_id = chapter_id
                section.level = chapter.level + 1
                # Also update leaf levels
                for child_id in section.children_ids:
                    if child_id in self.nodes:
                        self.nodes[child_id].level = section.level + 1

            chapters.append(chapter)
            self.nodes[chapter_id] = chapter

        # Update root children
        root.children_ids = [c.node_id for c in chapters]

    def _build_from_clustering(
        self,
        chunks: List[Chunk],
        root: HierarchyNode,
        embeddings: Optional[List[List[float]]] = None
    ) -> None:
        """
        Build hierarchy by clustering similar chunks.

        Used when documents have no clear structure.
        Requires embeddings for similarity-based clustering.
        """
        # Create leaf nodes
        leaf_nodes = []
        for i, chunk in enumerate(chunks):
            node_id = self._generate_node_id(root.title, chunk.chunk_id, str(i))

            node = HierarchyNode(
                node_id=node_id,
                text=chunk.content,
                title=f"Chunk {i + 1}",
                level=self.config.max_depth,
                metadata={
                    "document_name": chunk.metadata.document_name,
                    "chunk_index": chunk.metadata.chunk_index,
                    "page_numbers": chunk.metadata.page_numbers,
                    "node_type": "leaf",
                },
                source_chunk_id=chunk.chunk_id,
            )

            if embeddings and i < len(embeddings):
                node.embedding = embeddings[i]

            leaf_nodes.append(node)
            self.nodes[node_id] = node

        # If we have embeddings, cluster the chunks
        if embeddings:
            self._cluster_nodes(leaf_nodes, root, embeddings)
        else:
            # Fall back to simple grouping
            self._group_leaves_into_sections(leaf_nodes, root)

    def _cluster_nodes(
        self,
        nodes: List[HierarchyNode],
        parent: HierarchyNode,
        embeddings: List[List[float]]
    ) -> None:
        """
        Cluster nodes using K-means on embeddings.

        Creates parent nodes for each cluster.
        """
        try:
            from sklearn.cluster import KMeans
            from sklearn.metrics import silhouette_score
        except ImportError:
            logger.warning("sklearn not available, falling back to simple grouping")
            self._group_leaves_into_sections(nodes, parent)
            return

        n_samples = len(nodes)
        if n_samples < self.config.min_cluster_size * 2:
            # Too few nodes to cluster meaningfully
            parent.children_ids = [n.node_id for n in nodes]
            for node in nodes:
                node.parent_id = parent.node_id
            return

        # Determine number of clusters
        # Rule of thumb: sqrt(N/10)
        n_clusters = max(
            2,
            min(
                self.config.target_clusters_per_level,
                int(np.sqrt(n_samples / 10))
            )
        )

        # Prepare embedding matrix
        X = np.array(embeddings[:len(nodes)])

        # Try different cluster counts and pick best
        best_score = -1
        best_labels = None
        best_k = n_clusters

        for k in range(max(2, n_clusters - 2), min(n_samples - 1, n_clusters + 3)):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                score = silhouette_score(X, labels)

                if score > best_score:
                    best_score = score
                    best_labels = labels
                    best_k = k
            except Exception:
                continue

        if best_labels is None:
            # Clustering failed, fall back
            self._group_leaves_into_sections(nodes, parent)
            return

        logger.info(f"Clustered {n_samples} nodes into {best_k} clusters (silhouette={best_score:.3f})")

        # Create cluster parent nodes
        cluster_nodes = []
        for cluster_id in range(best_k):
            cluster_members = [
                nodes[i] for i, label in enumerate(best_labels) if label == cluster_id
            ]

            if not cluster_members:
                continue

            # Create cluster node
            cluster_node_id = self._generate_node_id(
                parent.node_id,
                "cluster",
                str(cluster_id)
            )

            # Aggregate page numbers
            all_pages = []
            for member in cluster_members:
                all_pages.extend(member.metadata.get("page_numbers", []))

            cluster_node = HierarchyNode(
                node_id=cluster_node_id,
                text="",  # Will be filled with summary
                title=f"Topic Cluster {cluster_id + 1}",
                level=parent.level + 1,
                parent_id=parent.node_id,
                children_ids=[m.node_id for m in cluster_members],
                metadata={
                    "document_name": parent.metadata.get("document_name"),
                    "page_numbers": sorted(set(all_pages)) if all_pages else [],
                    "node_type": "cluster",
                    "member_count": len(cluster_members),
                }
            )

            # Update member parents
            for member in cluster_members:
                member.parent_id = cluster_node_id
                member.level = cluster_node.level + 1

            cluster_nodes.append(cluster_node)
            self.nodes[cluster_node_id] = cluster_node

        parent.children_ids = [c.node_id for c in cluster_nodes]

    def get_node(self, node_id: str) -> Optional[HierarchyNode]:
        """Get node by ID."""
        return self.nodes.get(node_id)

    def get_children(self, node_id: str) -> List[HierarchyNode]:
        """Get child nodes."""
        node = self.nodes.get(node_id)
        if not node:
            return []
        return [self.nodes[cid] for cid in node.children_ids if cid in self.nodes]

    def get_parent(self, node_id: str) -> Optional[HierarchyNode]:
        """Get parent node."""
        node = self.nodes.get(node_id)
        if not node or not node.parent_id:
            return None
        return self.nodes.get(node.parent_id)

    def get_siblings(self, node_id: str) -> List[HierarchyNode]:
        """Get sibling nodes (same parent)."""
        parent = self.get_parent(node_id)
        if not parent:
            return []
        return [
            self.nodes[cid]
            for cid in parent.children_ids
            if cid in self.nodes and cid != node_id
        ]

    def get_nodes_at_level(self, level: int) -> List[HierarchyNode]:
        """Get all nodes at a specific level."""
        return [n for n in self.nodes.values() if n.level == level]

    def get_leaves(self) -> List[HierarchyNode]:
        """Get all leaf nodes."""
        return [n for n in self.nodes.values() if n.is_leaf]

    def get_max_depth(self) -> int:
        """Get maximum depth of hierarchy."""
        if not self.nodes:
            return 0
        return max(n.level for n in self.nodes.values())


class RAPTORSummarizer:
    """
    RAPTOR-style recursive summarization.

    Builds summaries BOTTOM-UP:
    1. Summarize leaf nodes from their content
    2. Summarize parent nodes from children summaries
    3. Continue until reaching root
    """

    def __init__(
        self,
        llm_provider=None,
        config: Optional[HierarchyConfig] = None
    ):
        """
        Initialize summarizer.

        Args:
            llm_provider: LLM provider for generating summaries
            config: Hierarchy configuration
        """
        self.llm = llm_provider
        self.config = config or HierarchyConfig()

    def summarize_hierarchy(
        self,
        nodes: Dict[str, HierarchyNode],
        use_llm: bool = True
    ) -> Dict[str, HierarchyNode]:
        """
        Generate summaries for all nodes bottom-up.

        Args:
            nodes: Dictionary of nodes to summarize
            use_llm: If True, use LLM; else use extractive summary

        Returns:
            Updated nodes dictionary with summaries
        """
        if not nodes:
            return nodes

        # Find max depth
        max_depth = max(n.level for n in nodes.values())

        # Process bottom-up: leaves first, then parents
        for level in range(max_depth, -1, -1):
            level_nodes = [n for n in nodes.values() if n.level == level]

            for node in level_nodes:
                if node.is_leaf:
                    # Leaf: summarize content
                    node.summary = self._summarize_content(
                        node.text,
                        self.config.leaf_summary_sentences,
                        use_llm
                    )
                else:
                    # Parent: summarize children summaries
                    children_summaries = []
                    for child_id in node.children_ids:
                        if child_id in nodes:
                            child = nodes[child_id]
                            children_summaries.append(
                                f"{child.title}: {child.summary}"
                            )

                    sentences = (
                        self.config.chapter_summary_sentences
                        if level <= 1
                        else self.config.parent_summary_sentences
                    )

                    node.summary = self._summarize_children(
                        children_summaries,
                        sentences,
                        use_llm
                    )

            logger.info(f"Summarized {len(level_nodes)} nodes at level {level}")

        return nodes

    def _summarize_content(
        self,
        text: str,
        num_sentences: int,
        use_llm: bool
    ) -> str:
        """Summarize content text."""
        if not text.strip():
            return ""

        if use_llm and self.llm:
            return self._llm_summarize(text, num_sentences)
        else:
            return self._extractive_summarize(text, num_sentences)

    def _summarize_children(
        self,
        children_summaries: List[str],
        num_sentences: int,
        use_llm: bool
    ) -> str:
        """Summarize children summaries."""
        if not children_summaries:
            return ""

        combined = "\n".join(children_summaries)

        if use_llm and self.llm:
            prompt = f"""Summarize the following sub-sections in {num_sentences} sentences.
Include key terms that someone searching for this information would use.
Focus on what specific concepts/topics are covered.

Sub-sections:
{combined}

Summary:"""
            try:
                return self.llm.generate(prompt).strip()
            except Exception as e:
                logger.warning(f"LLM summarization failed: {e}")
                return self._extractive_summarize(combined, num_sentences)
        else:
            return self._extractive_summarize(combined, num_sentences)

    def _llm_summarize(self, text: str, num_sentences: int) -> str:
        """Use LLM to generate summary."""
        prompt = f"""Summarize the following content in {num_sentences} sentences.
Include key terms that someone searching for this information would use.
Focus on what specific provisions/rules/concepts are covered.

Content: {text[:3000]}  # Limit input

Summary:"""

        try:
            return self.llm.generate(prompt).strip()
        except Exception as e:
            logger.warning(f"LLM summarization failed: {e}")
            return self._extractive_summarize(text, num_sentences)

    def _extractive_summarize(self, text: str, num_sentences: int) -> str:
        """
        Simple extractive summary: take first N sentences.

        This is a fallback when LLM is not available.
        """
        # Split into sentences (simple approach)
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())

        # Filter out very short sentences
        sentences = [s for s in sentences if len(s) > 20]

        # Take first N sentences
        selected = sentences[:num_sentences]

        if not selected:
            # If no sentences, take first 200 chars
            return text[:200].strip() + "..."

        return " ".join(selected)


class HierarchicalIndex:
    """
    Hierarchical index for multi-scale retrieval.

    Stores nodes at all levels and enables searching across
    the entire hierarchy, letting similarity scores determine
    the appropriate level.
    """

    def __init__(
        self,
        embedding_model=None,
        vector_store=None
    ):
        """
        Initialize index.

        Args:
            embedding_model: Model for generating embeddings
            vector_store: Vector database for storage
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.nodes: Dict[str, HierarchyNode] = {}

    def build_index(
        self,
        nodes: Dict[str, HierarchyNode],
        embed_summaries: bool = True
    ) -> None:
        """
        Build index from hierarchy nodes.

        Args:
            nodes: Dictionary of nodes to index
            embed_summaries: If True, embed summary+title; else embed full text
        """
        self.nodes = nodes

        if not self.embedding_model:
            logger.warning("No embedding model provided, skipping embedding generation")
            return

        # Generate embeddings for all nodes
        texts_to_embed = []
        node_ids = []

        for node_id, node in nodes.items():
            if embed_summaries and node.summary:
                text = f"{node.title}. {node.summary}"
            else:
                text = node.text if node.text else node.title

            texts_to_embed.append(text)
            node_ids.append(node_id)

        # Batch embed
        if texts_to_embed:
            embeddings = self.embedding_model.embed_batch(texts_to_embed)

            for node_id, embedding in zip(node_ids, embeddings):
                self.nodes[node_id].embedding = embedding

        logger.info(f"Generated embeddings for {len(node_ids)} nodes")

    def search(
        self,
        query: str,
        top_k: int = 10,
        level_filter: Optional[int] = None,
        include_context: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Search across all hierarchy levels.

        Args:
            query: Search query
            top_k: Number of results to return
            level_filter: If set, only search this level
            include_context: If True, include parent context in results

        Returns:
            List of search results with node info and scores
        """
        if not self.embedding_model:
            raise ValueError("No embedding model available for search")

        # Embed query
        query_embedding = self.embedding_model.embed(query)

        # Search all nodes (or filtered by level)
        candidates = []
        for node in self.nodes.values():
            if level_filter is not None and node.level != level_filter:
                continue

            if node.embedding:
                score = self._cosine_similarity(query_embedding, node.embedding)
                candidates.append((node, score))

        # Sort by score
        candidates.sort(key=lambda x: x[1], reverse=True)

        # Build results
        results = []
        for node, score in candidates[:top_k]:
            result = {
                "node_id": node.node_id,
                "title": node.title,
                "text": node.text,
                "summary": node.summary,
                "score": score,
                "level": node.level,
                "metadata": node.metadata,
            }

            if include_context and node.parent_id:
                parent = self.nodes.get(node.parent_id)
                if parent:
                    result["parent_context"] = {
                        "title": parent.title,
                        "summary": parent.summary,
                        "hierarchy_path": self._build_hierarchy_path(node),
                    }

            results.append(result)

        return results

    def _cosine_similarity(
        self,
        vec1: List[float],
        vec2: List[float]
    ) -> float:
        """Calculate cosine similarity between two vectors."""
        a = np.array(vec1)
        b = np.array(vec2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _build_hierarchy_path(self, node: HierarchyNode) -> str:
        """Build hierarchy path string for a node."""
        path_parts = [node.title]
        current = node

        while current.parent_id:
            parent = self.nodes.get(current.parent_id)
            if parent:
                path_parts.insert(0, parent.title)
                current = parent
            else:
                break

        return " > ".join(path_parts)

    def get_node_with_context(self, node_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a node with full context (parent summary, siblings).

        Useful for enriching retrieval results before sending to LLM.
        """
        node = self.nodes.get(node_id)
        if not node:
            return None

        result = {
            "node": node.to_dict(),
            "hierarchy_path": self._build_hierarchy_path(node),
        }

        # Add parent context
        if node.parent_id:
            parent = self.nodes.get(node.parent_id)
            if parent:
                result["parent"] = {
                    "title": parent.title,
                    "summary": parent.summary,
                }

        # Add sibling info
        if node.parent_id:
            parent = self.nodes.get(node.parent_id)
            if parent:
                siblings = [
                    {"title": self.nodes[sid].title, "node_id": sid}
                    for sid in parent.children_ids
                    if sid in self.nodes and sid != node_id
                ]
                result["siblings"] = siblings

        return result


def build_document_hierarchy(
    chunks: List[Chunk],
    document_name: str,
    embedding_model=None,
    llm_provider=None,
    use_llm_summaries: bool = False,
    config: Optional[HierarchyConfig] = None
) -> Tuple[Dict[str, HierarchyNode], HierarchicalIndex]:
    """
    Convenience function to build complete hierarchy from chunks.

    Args:
        chunks: Document chunks
        document_name: Name of the document
        embedding_model: Model for generating embeddings
        llm_provider: LLM for generating summaries (optional)
        use_llm_summaries: Whether to use LLM for summaries
        config: Hierarchy configuration

    Returns:
        Tuple of (nodes dictionary, hierarchical index)
    """
    config = config or HierarchyConfig()

    # Build hierarchy structure
    builder = HierarchyBuilder(config)
    nodes = builder.build_from_chunks(chunks, document_name)

    # Generate summaries
    summarizer = RAPTORSummarizer(llm_provider, config)
    nodes = summarizer.summarize_hierarchy(nodes, use_llm=use_llm_summaries)

    # Build searchable index
    index = HierarchicalIndex(embedding_model)
    index.build_index(nodes, embed_summaries=config.embed_summary)

    return nodes, index


# Export public API
__all__ = [
    "DocumentType",
    "HierarchyNode",
    "HierarchyConfig",
    "HierarchyBuilder",
    "RAPTORSummarizer",
    "HierarchicalIndex",
    "build_document_hierarchy",
]
