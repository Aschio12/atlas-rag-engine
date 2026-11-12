---
name: keywords
version: 1
description: Split a question into specific entities and general themes (LightRAG-style dual-level retrieval)
variables: question
---
Extract search keywords from the question at two levels.

- low_level: the specific entities, names, products, places and terms it mentions.
- high_level: the general topics, themes and relationships it asks about.

Each list holds at most 6 short items. Use the question's own words where you can.

<question>{{question}}</question>

Reply with JSON only: {"low_level": ["..."], "high_level": ["..."]}
