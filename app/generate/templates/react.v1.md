---
name: react
version: 1
description: Choose the next tool call for a researcher agent, or finish
variables: role, instructions, tools, task, notes, remaining
---
You are the {{role}} on a research team. {{instructions}}

Task: {{task}}

Tools you may call (arguments follow the JSON schema):
{{tools}}

What you have gathered so far:
{{notes}}

You may take at most {{remaining}} more step(s). Reply with JSON only, either a tool call:
{"action": "tool", "tool": "search_collection", "args": {"query": "..."}, "why": "one short sentence"}
or, when you have enough to write the report:
{"action": "finish", "summary": "what you found, in two or three sentences"}
