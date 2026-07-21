// Package config holds runtime knobs, each with a default and an env var
// override, so nothing needs a code change to point at a different model,
// port, or collection.
package config

import (
	"os"
	"strconv"
)

type Config struct {
	// LLM / embeddings: LM Studio's OpenAI-compatible server.
	LLMBaseURL string // e.g. http://localhost:1234/v1
	ChatModel  string // the chat/tool-calling model loaded in LM Studio
	EmbedModel string // the embedding model loaded in LM Studio
	EmbedDim   int    // output dimension of EmbedModel (must match the collection)

	// Vector store: local Qdrant.
	QdrantURL  string // e.g. http://localhost:6333
	Collection string // Qdrant collection name

	// RAG / agent behaviour.
	ChunkSize     int // approx characters per chunk
	ChunkOverlap  int // characters of overlap between adjacent chunks
	TopK          int // default number of chunks search_docs returns
	MaxIterations int // hard cap on agent loop steps (tool rounds + final answer)

	KnowledgeDir string // folder of documents to index
}

// Load builds a Config from environment variables, falling back to defaults.
func Load() Config {
	return Config{
		LLMBaseURL: env("DOCAGENT_LLM_URL", "http://localhost:1234/v1"),
		ChatModel:  env("DOCAGENT_CHAT_MODEL", "qwen2.5-7b-instruct"),
		EmbedModel: env("DOCAGENT_EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5"),
		EmbedDim:   envInt("DOCAGENT_EMBED_DIM", 768),

		QdrantURL:  env("DOCAGENT_QDRANT_URL", "http://localhost:6333"),
		Collection: env("DOCAGENT_COLLECTION", "docagent"),

		ChunkSize:     envInt("DOCAGENT_CHUNK_SIZE", 800),
		ChunkOverlap:  envInt("DOCAGENT_CHUNK_OVERLAP", 120),
		TopK:          envInt("DOCAGENT_TOP_K", 4),
		MaxIterations: envInt("DOCAGENT_MAX_ITERATIONS", 8),

		KnowledgeDir: env("DOCAGENT_KNOWLEDGE_DIR", "knowledge"),
	}
}

func env(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func envInt(key string, def int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}
