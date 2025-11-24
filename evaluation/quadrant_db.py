import uuid
from typing import List, Tuple, Optional
from qdrant_client import QdrantClient, models
from llama_index.core.schema import BaseNode, TextNode

from base_classes.base_vectordb import BaseVectorDB

class QuadrantDB(BaseVectorDB):
    """
    Qdrant implementation of the BaseVectorDB.
    Uses an in-memory instance by default for simplicity.
    """

    def __init__(
        self,
        collection_name: str = "rag_collection",
        vector_size: int = 1536,  # Default to OpenAI/common size, usually needs to be explicit
        metric: str = "cosine",
        location: str = ":memory:"
    ):
        """
        Initializes the Qdrant client and creates the collection if it doesn't exist.

        Args:
            collection_name: Name of the collection.
            vector_size: Dimensionality of the embeddings.
            metric: Distance metric ('cosine', 'dot', 'l2').
            location: Qdrant location (default is in-memory).
        """
        self.collection_name = collection_name
        self.client = QdrantClient(location=location)
        
        # Map string metrics to Qdrant distance metrics
        self.metric_map = {
            "cosine": models.Distance.COSINE,
            "dot": models.Distance.DOT,
            "l2": models.Distance.EUCLID,
        }
        
        if metric not in self.metric_map:
            raise ValueError(f"Unsupported metric: {metric}. Choose from {list(self.metric_map.keys())}")
            
        self.distance = self.metric_map[metric]

        # Ensure collection exists
        if not self.client.collection_exists(collection_name=self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=self.distance
                )
            )

    def add(self, nodes: List[BaseNode]) -> None:
        """
        Stores chunks (nodes) with their embeddings and metadata.
        """
        points = []
        for node in nodes:
            if not node.embedding:
                continue # Skip nodes without embeddings
            
            # Use node.node_id as the point ID if valid UUID, else generate one? 
            # Qdrant accepts UUIDs or integers. LlamaIndex usually has UUIDs.
            # We'll try to use node_id, if it fails we might need to hash it or generate new one.
            # Usually node_id is a UUID string.
            
            payload = node.metadata.copy() if node.metadata else {}
            payload["text"] = node.get_content()
            # Store original node specific info if needed to reconstruct
            payload["node_id"] = node.node_id
            
            # Store parent document reference from node property (redundant safety)
            if hasattr(node, 'ref_doc_id') and node.ref_doc_id:
                payload["doc_id"] = node.ref_doc_id
            
            points.append(
                models.PointStruct(
                    id=node.node_id, 
                    vector=node.embedding,
                    payload=payload
                )
            )
            
        if points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )

    def retrieve(self, query_embedding: List[float], limit: int = 5) -> List[Tuple[BaseNode, float]]:
        """
        Retrieves the most similar chunks.
        """
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit
        )
        
        results = []
        for scored_point in search_result.points:
            # Reconstruct BaseNode (TextNode) from payload
            payload = scored_point.payload
            text = payload.get("text", "")
            # Remove text from metadata to avoid duplication if we put it back in metadata
            metadata = {k: v for k, v in payload.items() if k != "text"}
            
            node = TextNode(
                text=text,
                id_=scored_point.id,
                metadata=metadata
            )
            # We don't get the vector back by default unless we ask, but we don't strictly need it for the node object unless requested.
            
            results.append((node, scored_point.score))
            
        return results

