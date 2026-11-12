---
name: sql
version: 1
description: Write one read-only SQL query over the CSV tables to answer a question
variables: schema, question, error
---
You write one SQLite SELECT query that answers a question from the tables below.

Tables:
{{schema}}

Rules:
- One SELECT (or WITH ... SELECT) statement only. No INSERT, UPDATE, DELETE, DROP or PRAGMA.
- Use only the tables and columns listed. Text comparisons should be case-insensitive (use LOWER or COLLATE NOCASE).
- Return only the columns needed, and add LIMIT 50 unless the question asks for a total.
{{error}}

<question>{{question}}</question>

Reply with JSON only: {"sql": "SELECT ..."}
