// Package llm is a dependency-free client for an OpenAI-compatible chat server
// (LM Studio). Structs mirror the OpenAI wire format directly — no translation
// layer between Go and what actually goes over HTTP.
package llm

// Message is one turn in a conversation. Roles:
//
//	system    — frames the whole conversation
//	user      — a human turn
//	assistant — the model's turn; may carry ToolCalls instead of, or with, text
//	tool      — a tool result; ToolCallID links it back to the ToolCall it answers
type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	Name       string     `json:"name,omitempty"`
}

// ToolCall is a function call the model wants run. Arguments comes in as raw
// JSON text, unmarshalled by whoever dispatches it.
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"` // always "function"
	Function FunctionCall `json:"function"`
}

type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// Tool is a function definition advertised to the model. Parameters is a JSON
// Schema object describing the arguments.
type Tool struct {
	Type     string       `json:"type"` // always "function"
	Function ToolFunction `json:"function"`
}

type ToolFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

type ChatRequest struct {
	Model       string    `json:"model"`
	Messages    []Message `json:"messages"`
	Tools       []Tool    `json:"tools,omitempty"`
	ToolChoice  string    `json:"tool_choice,omitempty"` // "auto"
	Temperature float64   `json:"temperature"`
}

type ChatResponse struct {
	Choices []struct {
		Message      Message `json:"message"`
		FinishReason string  `json:"finish_reason"`
	} `json:"choices"`
}
