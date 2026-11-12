---
name: rewrite_query
version: 1
description: Write a better search query after a search returned nothing useful
variables: question, tried, titles
---
A search for the question below did not return passages that help. Write one better search query: use the words a document would use (synonyms, the specific terms, the full names), drop filler words, and do not repeat a query that was already tried.

<question>{{question}}</question>

Queries already tried:
{{tried}}

Titles of the unhelpful results (they may hint at what the documents call things):
{{titles}}

Reply with JSON only: {"query": "..."}
