// Package agent runs the tool-calling loop: hand-rolled, no framework. Send
// conversation + tool defs, model answers or asks for tools, run the tools,
// feed results back, repeat until done or we hit the step cap.
package agent

import (
	"context"
	"fmt"
	"io"
	"strings"

	"docagent/internal/config"
	"docagent/internal/llm"
)

const systemPrompt = `You are docagent, a helpful assistant that answers questions using a local knowledge base.

Rules:
- For anything about the documents or any fact you are unsure of, call search_docs first and answer from what it returns. Do not invent facts.
- If a search result looks relevant but incomplete, call read_doc to get the full document.
- For any arithmetic, call the calculator tool rather than computing in your head.
- When you cite information, mention the source filename.
- When you have enough information, give a clear, direct final answer with no tool call.`

type Agent struct {
	cfg     config.Config
	llm     *llm.Client
	tools   *Toolbox
	out     io.Writer     // tool trace goes here
	history []llm.Message // no system prompt in here, added per-request
}

func New(cfg config.Config, l *llm.Client, tools *Toolbox, out io.Writer) *Agent {
	return &Agent{cfg: cfg, llm: l, tools: tools, out: out}
}

// Reset clears the conversation history.
func (a *Agent) Reset() { a.history = nil }

// Ask runs one turn through the loop and returns the final answer, streaming
// tool activity to a.out along the way.
func (a *Agent) Ask(ctx context.Context, userInput string) (string, error) {
	a.history = append(a.history, llm.Message{Role: "user", Content: userInput})

	for step := 0; step < a.cfg.MaxIterations; step++ {
		// last step: drop tools, force a text answer instead of another tool call
		lastStep := step == a.cfg.MaxIterations-1

		req := llm.ChatRequest{
			Model:       a.cfg.ChatModel,
			Messages:    append([]llm.Message{{Role: "system", Content: systemPrompt}}, a.history...),
			Temperature: 0.2,
		}
		if !lastStep {
			req.Tools = a.tools.Definitions()
		}

		msg, err := a.llm.ChatCompletion(ctx, req)
		if err != nil {
			return "", err
		}
		a.history = append(a.history, msg)

		// no tool calls means the model is done
		if len(msg.ToolCalls) == 0 {
			return strings.TrimSpace(msg.Content), nil
		}

		// run each requested tool, feed the result back keyed to its ToolCallID
		if c := strings.TrimSpace(msg.Content); c != "" {
			fmt.Fprintf(a.out, "  · %s\n", c) // interim thinking text before the calls
		}
		for _, call := range msg.ToolCalls {
			result, isErr := a.tools.Dispatch(ctx, call.Function.Name, call.Function.Arguments)
			a.trace(call, result, isErr)
			a.history = append(a.history, llm.Message{
				Role:       "tool",
				ToolCallID: call.ID,
				Name:       call.Function.Name,
				Content:    result,
			})
		}
	}

	// hit the step cap without a final answer — small models can loop, so
	// surface that instead of hanging forever
	return "", fmt.Errorf("stopped after %d steps without a final answer (try rephrasing, or raise DOCAGENT_MAX_ITERATIONS)", a.cfg.MaxIterations)
}

// trace prints a tool call and a short preview of its result.
func (a *Agent) trace(call llm.ToolCall, result string, isErr bool) {
	args := strings.TrimSpace(call.Function.Arguments)
	marker := "→"
	if isErr {
		marker = "✗"
	}
	fmt.Fprintf(a.out, "  %s %s %s\n", marker, call.Function.Name, args)
	fmt.Fprintf(a.out, "    ⤷ %s\n", preview(result, 160))
}

func preview(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ") // one line, no newlines
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
