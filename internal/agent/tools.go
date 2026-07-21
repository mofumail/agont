package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"docagent/internal/config"
	"docagent/internal/llm"
	"docagent/internal/rag"
)

// Toolbox routes the model's tool calls to Go functions. New tool = add it to
// Definitions() and handle it in Dispatch().
type Toolbox struct {
	cfg   config.Config
	store *rag.Store
}

func NewToolbox(cfg config.Config, store *rag.Store) *Toolbox {
	return &Toolbox{cfg: cfg, store: store}
}

// Definitions returns the tool specs advertised to the model. Descriptions spell
// out *when* to call each tool, not just what it does — small models pick tools
// more reliably when told the trigger.
func (t *Toolbox) Definitions() []llm.Tool {
	return []llm.Tool{
		{
			Type: "function",
			Function: llm.ToolFunction{
				Name: "search_docs",
				Description: "Semantic search over the local knowledge base. Call this whenever " +
					"the user asks about the documents, a concept, or any fact you are not certain " +
					"of — answer from retrieved text, not from memory. Returns the most relevant " +
					"chunks with their source filename.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"query": map[string]any{
							"type":        "string",
							"description": "What to search for, phrased as a natural-language query.",
						},
						"top_k": map[string]any{
							"type":        "integer",
							"description": fmt.Sprintf("How many chunks to return (default %d).", t.cfg.TopK),
						},
					},
					"required": []string{"query"},
				},
			},
		},
		{
			Type: "function",
			Function: llm.ToolFunction{
				Name: "read_doc",
				Description: "Read a whole document by filename. Call this after search_docs when a " +
					"chunk looks relevant and you need the full surrounding context. Use the exact " +
					"filename from a search result (e.g. \"qdrant.md\").",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"name": map[string]any{
							"type":        "string",
							"description": "The document filename, exactly as shown in a search result.",
						},
					},
					"required": []string{"name"},
				},
			},
		},
		{
			Type: "function",
			Function: llm.ToolFunction{
				Name: "calculator",
				Description: "Evaluate an arithmetic expression (+ - * / and parentheses). Call this " +
					"for any calculation instead of doing the arithmetic yourself.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"expression": map[string]any{
							"type":        "string",
							"description": "e.g. \"3 * (4 + 2) / 1.5\"",
						},
					},
					"required": []string{"expression"},
				},
			},
		},
	}
}

// Dispatch runs the named tool with the model-supplied JSON arguments. Never
// panics on bad input — a malformed call comes back as an error string with
// isErr=true so the model can see it and retry.
func (t *Toolbox) Dispatch(ctx context.Context, name, argsJSON string) (result string, isErr bool) {
	switch name {
	case "search_docs":
		var a struct {
			Query string `json:"query"`
			TopK  int    `json:"top_k"`
		}
		if err := json.Unmarshal([]byte(argsJSON), &a); err != nil {
			return fmt.Sprintf("invalid arguments: %v", err), true
		}
		if strings.TrimSpace(a.Query) == "" {
			return "the 'query' argument is required", true
		}
		topK := a.TopK
		if topK <= 0 {
			topK = t.cfg.TopK
		}
		chunks, err := t.store.Retrieve(ctx, a.Query, topK)
		if err != nil {
			return fmt.Sprintf("search failed: %v", err), true
		}
		return formatChunks(chunks), false

	case "read_doc":
		var a struct {
			Name string `json:"name"`
		}
		if err := json.Unmarshal([]byte(argsJSON), &a); err != nil {
			return fmt.Sprintf("invalid arguments: %v", err), true
		}
		text, err := t.store.ReadDoc(a.Name)
		if err != nil {
			return err.Error(), true
		}
		return text, false

	case "calculator":
		var a struct {
			Expression string `json:"expression"`
		}
		if err := json.Unmarshal([]byte(argsJSON), &a); err != nil {
			return fmt.Sprintf("invalid arguments: %v", err), true
		}
		val, err := evalArithmetic(a.Expression)
		if err != nil {
			return fmt.Sprintf("cannot evaluate %q: %v", a.Expression, err), true
		}
		return formatNumber(val), false

	default:
		return fmt.Sprintf("unknown tool %q", name), true
	}
}

func formatChunks(chunks []rag.Chunk) string {
	if len(chunks) == 0 {
		return "No relevant documents found."
	}
	var b strings.Builder
	for i, c := range chunks {
		fmt.Fprintf(&b, "[%d] %s (chunk %d)\n%s\n\n", i+1, c.Doc, c.Index, strings.TrimSpace(c.Text))
	}
	return strings.TrimSpace(b.String())
}

func formatNumber(f float64) string {
	s := fmt.Sprintf("%.6f", f)
	s = strings.TrimRight(s, "0")
	s = strings.TrimRight(s, ".")
	if s == "" || s == "-" {
		return "0"
	}
	return s
}
