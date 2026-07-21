// Package rag turns a folder of documents into searchable vectors (ingest) and
// answers queries with the most relevant chunks (retrieve). Wires together the
// embedding model (llm) and the vector store (qdrant); knows nothing about the
// agent loop.
package rag

import (
	"context"
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"docagent/internal/config"
	"docagent/internal/llm"
	"docagent/internal/qdrant"
)

type Store struct {
	cfg config.Config
	llm *llm.Client
	qd  *qdrant.Client
}

func New(cfg config.Config, l *llm.Client, qd *qdrant.Client) *Store {
	return &Store{cfg: cfg, llm: l, qd: qd}
}

// Chunk is a slice of a document, the unit we embed and retrieve.
type Chunk struct {
	Doc   string // source filename, e.g. "qdrant.md"
	Index int    // position of this chunk within the doc
	Text  string
}

// Retrieve embeds the query and returns the topK most similar chunks.
func (s *Store) Retrieve(ctx context.Context, query string, topK int) ([]Chunk, error) {
	vecs, err := s.llm.Embed(ctx, s.cfg.EmbedModel, []string{query})
	if err != nil {
		return nil, fmt.Errorf("embed query: %w", err)
	}
	hits, err := s.qd.Search(ctx, s.cfg.Collection, vecs[0], topK)
	if err != nil {
		return nil, fmt.Errorf("vector search: %w", err)
	}
	chunks := make([]Chunk, 0, len(hits))
	for _, h := range hits {
		chunks = append(chunks, Chunk{
			Doc:   asString(h.Payload["doc"]),
			Index: asInt(h.Payload["chunk_index"]),
			Text:  asString(h.Payload["text"]),
		})
	}
	return chunks, nil
}

// Count reports how many points are stored (0 means "needs ingest").
func (s *Store) Count(ctx context.Context) (int, error) {
	return s.qd.Count(ctx, s.cfg.Collection)
}

// EnsureCollection creates the Qdrant collection if needed.
func (s *Store) EnsureCollection(ctx context.Context) error {
	return s.qd.EnsureCollection(ctx, s.cfg.Collection, s.cfg.EmbedDim, "Cosine")
}

// Ingest reads every document under KnowledgeDir, chunks it, embeds the chunks,
// and upserts them into Qdrant. It returns the number of chunks indexed.
func (s *Store) Ingest(ctx context.Context) (int, error) {
	chunks, err := s.loadChunks()
	if err != nil {
		return 0, err
	}
	if len(chunks) == 0 {
		return 0, fmt.Errorf("no documents found in %s", s.cfg.KnowledgeDir)
	}

	// batch the embed calls — a big knowledge folder shouldn't go out as one giant request
	const batch = 32
	var points []qdrant.Point
	for start := 0; start < len(chunks); start += batch {
		end := min(start+batch, len(chunks))
		texts := make([]string, 0, end-start)
		for _, c := range chunks[start:end] {
			texts = append(texts, c.Text)
		}
		vecs, err := s.llm.Embed(ctx, s.cfg.EmbedModel, texts)
		if err != nil {
			return 0, fmt.Errorf("embed chunks [%d:%d]: %w", start, end, err)
		}
		for i, c := range chunks[start:end] {
			points = append(points, qdrant.Point{
				ID:     pointID(c.Doc, c.Index),
				Vector: vecs[i],
				Payload: map[string]any{
					"doc":         c.Doc,
					"chunk_index": c.Index,
					"text":        c.Text,
				},
			})
		}
	}
	if err := s.qd.Upsert(ctx, s.cfg.Collection, points); err != nil {
		return 0, fmt.Errorf("upsert points: %w", err)
	}
	return len(points), nil
}

// ReadDoc returns a document's contents by filename, validated against the
// knowledge directory — no absolute paths, no traversal. This is the security
// boundary for the read_doc tool; never open a raw model-supplied path.
func (s *Store) ReadDoc(name string) (string, error) {
	clean := filepath.Clean("/" + name) // root it to kill any ".."
	clean = strings.TrimPrefix(clean, "/")
	full := filepath.Join(s.cfg.KnowledgeDir, clean)

	root, err := filepath.Abs(s.cfg.KnowledgeDir)
	if err != nil {
		return "", err
	}
	abs, err := filepath.Abs(full)
	if err != nil {
		return "", err
	}
	if abs != root && !strings.HasPrefix(abs, root+string(os.PathSeparator)) {
		return "", fmt.Errorf("refusing to read outside the knowledge directory: %q", name)
	}
	data, err := os.ReadFile(abs)
	if err != nil {
		return "", fmt.Errorf("read %q: %w", name, err)
	}
	return string(data), nil
}

// ListDocs returns the filenames available to the agent.
func (s *Store) ListDocs() ([]string, error) {
	entries, err := os.ReadDir(s.cfg.KnowledgeDir)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, e := range entries {
		if !e.IsDir() && isText(e.Name()) {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	return names, nil
}

// loadChunks reads and chunks every text document under KnowledgeDir.
func (s *Store) loadChunks() ([]Chunk, error) {
	names, err := s.ListDocs()
	if err != nil {
		return nil, err
	}
	var chunks []Chunk
	for _, name := range names {
		data, err := os.ReadFile(filepath.Join(s.cfg.KnowledgeDir, name))
		if err != nil {
			return nil, err
		}
		for i, text := range splitText(string(data), s.cfg.ChunkSize, s.cfg.ChunkOverlap) {
			chunks = append(chunks, Chunk{Doc: name, Index: i, Text: text})
		}
	}
	return chunks, nil
}

// splitText breaks text into ~size-character windows overlapping by `overlap`
// characters, preferring a paragraph/sentence boundary near the edge so chunks
// stay readable. Simple stand-in for real token-based chunking.
func splitText(text string, size, overlap int) []string {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	runes := []rune(text)
	if len(runes) <= size {
		return []string{text}
	}

	var chunks []string
	start := 0
	for start < len(runes) {
		end := min(start+size, len(runes))
		if end < len(runes) {
			// nudge end back to a natural boundary in the last quarter of the window
			if b := lastBoundary(runes, start+(size*3/4), end); b > start {
				end = b
			}
		}
		chunk := strings.TrimSpace(string(runes[start:end]))
		if chunk != "" {
			chunks = append(chunks, chunk)
		}
		if end >= len(runes) {
			break
		}
		start = max(end-overlap, start+1)
	}
	return chunks
}

// lastBoundary finds the last paragraph/sentence break in runes[lo:hi],
// returning the index just after it, or -1 if none.
func lastBoundary(runes []rune, lo, hi int) int {
	for i := hi - 1; i > lo; i-- {
		switch runes[i] {
		case '\n':
			return i + 1
		case '.', '!', '?':
			if i+1 < len(runes) && (runes[i+1] == ' ' || runes[i+1] == '\n') {
				return i + 1
			}
		}
	}
	return -1
}

// pointID derives a stable ID from (doc, index) so re-ingesting overwrites the
// same point instead of duplicating it.
func pointID(doc string, index int) uint64 {
	h := fnv.New64a()
	fmt.Fprintf(h, "%s#%d", doc, index)
	return h.Sum64() >> 1 // stay well within Qdrant's uint range
}

func isText(name string) bool {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".md", ".txt", ".markdown", ".text":
		return true
	}
	return false
}

func asString(v any) string {
	s, _ := v.(string)
	return s
}

func asInt(v any) int {
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	}
	return 0
}
