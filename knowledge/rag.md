# How RAG works in docagent

Retrieval-augmented generation (RAG) grounds a model's answers in your own data
instead of relying on what the model memorised during training. It has two
phases: an offline ingest phase and an online retrieval phase.

## Ingest (build the index)

1. **Load.** Read every text document under the `knowledge/` folder.
2. **Chunk.** Split each document into overlapping windows of roughly 800
   characters, breaking on sentence or paragraph boundaries where possible.
   Overlap (about 120 characters) keeps a fact from being split across a chunk
   boundary and lost.
3. **Embed.** Send each chunk to the embedding model, which returns a vector (a
   list of 768 numbers for nomic-embed-text). Vectors that are close together
   represent text with similar meaning.
4. **Store.** Upsert each vector into Qdrant along with a payload holding the
   source filename, chunk index, and the original text.

The point ID for each chunk is derived from its filename and position, so
re-indexing overwrites the same points instead of creating duplicates.

## Retrieval (answer a query)

1. **Embed the query** with the same embedding model.
2. **Search** Qdrant for the nearest stored vectors (cosine similarity).
3. **Return** the top-k chunks, which the agent reads and uses to write a
   grounded answer.

## Why a dedicated vector store

A small project could keep vectors in memory, but a dedicated service like
Qdrant is closer to a real production system: it persists data, scales beyond
memory, supports metadata filtering, and exposes a dashboard for inspection.
Using it here is good practice for what a real customer-facing system looks like.

## Limitations and next steps

This build uses pure semantic (vector) search with no reranking. Natural
extensions are: hybrid search (combine keyword + vector), a reranking model to
reorder the top results, and metadata filters (for example, restricting search
to a single document).
