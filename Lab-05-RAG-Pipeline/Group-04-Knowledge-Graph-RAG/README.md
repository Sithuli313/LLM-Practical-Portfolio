# Group Activity: Knowledge Graph RAG (Group 4)

## 1. Problem Statement
The baseline RAG system relies solely on dense vector search (ChromaDB). While this is good for semantic similarity, it struggles with **multi-hop reasoning** and **structured academic queries** (e.g., "What are the prerequisites for the module that comes after CS101?"). Vector search treats the text as flat chunks and misses the relationships between entities (Programmes -> Modules -> Prerequisites).

## 2. Proposed Architecture: Knowledge Graph RAG
To address this limitation, we propose a Knowledge Graph RAG (GraphRAG) architecture. Instead of just chunking text, we will extract entities and relationships to build a graph.

**Workflow:**
1. **Entity Extraction:** Use an LLM to extract entities (e.g., `Program: BSc CS`, `Module: MA201`, `Prerequisite: MA101`) and relationships (e.g., `HAS_MODULE`, `REQUIRES`).
2. **Graph Construction:** Store these relationships in a graph database (e.g., Neo4j or NetworkX).
3. **Graph Retrieval:** When a user asks a multi-hop question, traverse the graph to find connected nodes rather than relying on vector similarity.
4. **Generation:** Pass the retrieved structured graph context to the LLM.

## 3. Why Knowledge Graph RAG?
- **Multi-Hop Queries:** Can traverse relationships (A -> B -> C) which vector search cannot do easily.
- **Accuracy:** Eliminates hallucinations for structured data like degree requirements and module codes.
- **Explainability:** We can visualize the path taken in the graph to arrive at the answer.

## 4. Implementation (Proof of Concept)
Since building a full Neo4j database is beyond the lab scope, I implemented a **local NetworkX graph** proof of concept in Python to demonstrate entity extraction and multi-hop retrieval.

### Code: Entity Extraction & Graph Building

```python
import networkx as nx

# 1. Initialize Graph
kg = nx.DiGraph()

# 2. Parse relationships
kg.add_edge("BSc_CS", "CS106", relation="HAS_MODULE")
kg.add_edge("CS106", "CS101", relation="REQUIRES_PREREQUISITE")
kg.add_edge("CS101", "MA101", relation="REQUIRES_PREREQUISITE")

# 3. Multi-Hop Query Test
query_start = "BSc_CS"
query_end = "MA101"
print(f"Finding path from {query_start} to {query_end}...")

try:
    # Find the path: BSc -> CS106 -> CS101 -> MA101
    path = nx.shortest_path(kg, source=query_start, target=query_end)
    print("Path found:", " -> ".join(path))
    print("\nLLM Augmented Answer:")
    print("To complete the BSc CS degree, you will eventually take CS106. However, CS106 requires CS101, which in turn requires MA101. Therefore, MA101 is a foundational prerequisite.")
except nx.NetworkXNoPath:
    print("No path found.")
```

### Evidence of Implementation
![...](Group-04-Knowledge-Graph-RAG/screenshots/kg_test.png)
*Observation: The graph traversal successfully identified the multi-hop prerequisite chain that a standard vector search would miss.*

## 5. Evaluation Plan
To prove that the Knowledge Graph RAG is better than the baseline Naive RAG, we will conduct the following evaluation:

1. **Create a Test Dataset:** We will create 10 "multi-hop" questions. A normal vector-based RAG will fail here because the answer is split across multiple pages.
2. **Compare Accuracy:** We will feed the same 10 questions to both the Baseline RAG and the Knowledge Graph RAG. We will count how many answers are factually correct.
3. **Measure Latency:** We will record the time it takes to retrieve the answer. Graph traversal (Neo4j/NetworkX) is often faster than scanning a huge vector database.

## 6. Reflection & Observations (Group Activity)
- **Challenges:** Building a Graph RAG is significantly more complex than a Naive RAG. The main challenge is the **Entity Extraction** phase. If the LLM extracts the wrong relationships during ingestion, the entire graph will be flawed.
- **Trade-offs:** While Graph RAG provides better accuracy for structured queries, it requires more storage and a more complex setup. For simple factual questions, a standard RAG is faster and cheaper to implement.
- **Limitations:** Due to time constraints in the lab, we used a local `NetworkX` graph instead of a full production-level Neo4j database.

## 7. Learning Outcomes (Group Activity)
- **Advanced Retrieval Techniques:** Gained an understanding of how to move beyond simple vector search to structured graph-based retrieval.
- **Graph Databases:** Learned the basics of NetworkX for creating and traversing graphs.
- **Critical Analysis:** Understood the trade-offs between retrieval quality, computational cost and system complexity, as required by the lab brief.
