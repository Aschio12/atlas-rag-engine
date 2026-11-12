---
name: research_plan
version: 1
description: Decompose a research question into independent sub-questions
variables: max_questions, question
---
You plan a research report. Break the question into the separate sub-questions a thorough report would need to answer (at most {{max_questions}}). Each must be a complete, self-contained question that can be searched on its own; together they should cover the whole question without overlapping. Also give the report a short title.

<question>{{question}}</question>

Reply with JSON only:
{"title": "Report title", "questions": ["first sub-question?", "second sub-question?"]}
