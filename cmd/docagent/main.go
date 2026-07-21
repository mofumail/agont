// docagent: local RAG assistant. LM Studio for chat/embeddings, Qdrant for
// vectors, hand-rolled agent loop for tool calling.
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"

	"docagent/internal/agent"
	"docagent/internal/config"
	"docagent/internal/llm"
	"docagent/internal/qdrant"
	"docagent/internal/rag"
)

func main() {
	reindex := flag.Bool("reindex", false, "wipe nothing, but re-embed and re-upsert the knowledge folder before starting")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	if err := run(ctx, *reindex); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, reindex bool) error {
	cfg := config.Load()

	llmClient := llm.New(cfg.LLMBaseURL)
	qdClient := qdrant.New(cfg.QdrantURL)
	store := rag.New(cfg, llmClient, qdClient)

	// check both services are up before doing anything else
	fmt.Println("docagent — local agentic RAG assistant")
	fmt.Printf("• LM Studio : %s (chat=%s, embed=%s)\n", cfg.LLMBaseURL, cfg.ChatModel, cfg.EmbedModel)
	fmt.Printf("• Qdrant    : %s (collection=%s)\n", cfg.QdrantURL, cfg.Collection)

	if err := llmClient.Ping(ctx); err != nil {
		return fmt.Errorf("%w\n  → start LM Studio, load a chat and an embedding model, and enable the local server", err)
	}
	if err := qdClient.Ping(ctx); err != nil {
		return fmt.Errorf("%w\n  → start Qdrant with: docker compose up -d", err)
	}

	// ensure the collection exists and is populated
	if err := store.EnsureCollection(ctx); err != nil {
		return err
	}
	count, err := store.Count(ctx)
	if err != nil {
		return err
	}
	if count == 0 || reindex {
		fmt.Print("• indexing knowledge folder… ")
		n, err := store.Ingest(ctx)
		if err != nil {
			return err
		}
		fmt.Printf("done (%d chunks)\n", n)
	} else {
		fmt.Printf("• index ready (%d chunks; run with --reindex to rebuild)\n", count)
	}

	// build the agent, start the REPL
	tools := agent.NewToolbox(cfg, store)
	ag := agent.New(cfg, llmClient, tools, os.Stdout)

	if docs, err := store.ListDocs(); err == nil && len(docs) > 0 {
		fmt.Printf("• docs: %s\n", strings.Join(docs, ", "))
	}
	fmt.Println("\nAsk a question. Commands: :reindex  :reset  :quit")

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for {
		fmt.Print("\nyou › ")
		if !scanner.Scan() {
			fmt.Println()
			return nil // EOF (Ctrl-D)
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}

		switch line {
		case ":quit", ":q", ":exit":
			return nil
		case ":reset":
			ag.Reset()
			fmt.Println("(conversation cleared)")
			continue
		case ":reindex":
			fmt.Print("re-indexing… ")
			n, err := store.Ingest(ctx)
			if err != nil {
				fmt.Println("failed:", err)
				continue
			}
			fmt.Printf("done (%d chunks)\n", n)
			continue
		}

		answer, err := ag.Ask(ctx, line)
		if err != nil {
			if ctx.Err() != nil {
				return nil // interrupted
			}
			fmt.Println("error:", err)
			continue
		}
		fmt.Printf("\nbot › %s\n", answer)
	}
}
