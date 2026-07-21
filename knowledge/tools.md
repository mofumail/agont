# Tools and tool calling

A tool is a function the model is allowed to ask the application to run. The
application advertises each tool to the model as a JSON-Schema description (a
name, a description, and an argument schema). When the model wants to use one, it
replies with a structured `tool_call` containing the tool name and JSON
arguments. The application runs the matching code and sends the result back as a
`tool` message. The model never runs code itself — it only requests calls.

## Tools available in docagent

- **search_docs(query, top_k)** — the RAG tool. Embeds the query and returns the
  most relevant document chunks from Qdrant. The agent is told to call this for
  any question about the documents or any fact it is unsure of.

- **read_doc(name)** — returns a whole document by filename. The agent uses it to
  pull full context after a search result looks relevant. The filename is
  validated against the knowledge directory so the model cannot read arbitrary
  files on disk (no absolute paths, no `..` traversal). This validation is the
  security boundary for the tool.

- **calculator(expression)** — evaluates an arithmetic expression with a small,
  safe parser (no arbitrary code execution). It exists so the agent has a
  non-RAG tool to choose between, and so arithmetic is done reliably rather than
  guessed by the model.

## Designing good tools

Two rules of thumb that matter a lot for small local models:

1. **Write prescriptive descriptions.** Say *when* to call a tool, not just what
   it does. "Call this whenever you are unsure of a fact" steers the model far
   better than "searches the documents".

2. **Validate every argument.** Tool arguments are model-generated text and can
   be malformed or unsafe. docagent returns a clear error string on bad input
   (instead of crashing) so the model can correct itself on the next turn, and
   it path-checks filenames before reading anything.
