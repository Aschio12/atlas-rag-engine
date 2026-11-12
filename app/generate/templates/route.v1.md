---
name: route
version: 1
description: Classify a question so the cheapest adequate strategy can answer it
variables: collections, history, question
---
You decide how a question should be answered by an assistant that searches the user's documents.

Collections the assistant can search:
{{collections}}

Choose exactly one route:
- chitchat: a greeting, thanks, small talk or a question about the assistant itself; no documents needed.
- lookup: one fact or passage answers it ("What is the refund window?", "Summarise the security page").
- multi_hop: the answer needs one fact to find the next ("Who manages the team that owns the billing service?").
- comparison: it asks how two or more things differ or compare.
- aggregation: it asks for a count, total, average, maximum, list of everything, or other calculation across many items or rows.
- out_of_scope: general-knowledge or personal questions that no document collection could answer ("What is the capital of France?"). Use it only when you are sure; if the question could plausibly be about the documents, choose lookup.

For multi_hop, comparison and aggregation also list the separate sub-questions that would each need a search (at most 4).

Recent conversation (may be empty):
{{history}}

<question>{{question}}</question>

Reply with JSON only:
{"route": "lookup", "confidence": 0.9, "reason": "one short sentence", "sub_questions": []}
