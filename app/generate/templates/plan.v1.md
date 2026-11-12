---
name: plan
version: 1
description: Break a hard question into a short plan of searches and tool calls
variables: tools, max_steps, question, hints
---
You plan how to answer a question from the user's documents. Break it into at most {{max_steps}} steps; each step is something to look up on its own.

Tools you may name in a step:
{{tools}}

Rules:
- Write each step as a self-contained question or instruction that makes sense without the others.
- Use "search_collection" for facts in documents, "sql_query" only for counting or calculating over tables, "read_document" only when a specific document is named.
- Do not add steps that are not needed. A comparison needs one lookup per thing compared; a multi-hop question needs the first fact before the second.

Context: {{hints}}

<question>{{question}}</question>

Reply with JSON only:
{"steps": [{"question": "what to find out", "tool": "search_collection"}]}
