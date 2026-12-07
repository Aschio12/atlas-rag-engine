# Three 90-second demos

Each one shows one thing a plain "vector search plus a model" chatbot gets wrong. Run them on the
`docker compose up` demo (Kestrel documentation, local models). The words in quotes are a guide for
the voiceover, not lines to read out.

## 1. A question with two parts

**The point:** a question whose answer lives in two documents. One vector search tends to bring
back passages about one half; Atlas can split the question and search for each half.

**Question:** "How long are Pro plan logs kept, and what was the retention before version 2.4.0?"
The answer needs the monitoring page (30 days) and the release notes (14 days before 2.4.0).

| Time | Do | Say |
|---|---|---|
| 0:00 | Chat, Mode: **Simple**. Ask the question. | "One question, two facts, in two different documents." |
| 0:20 | Open **Inspect retrieval**, then **Try other settings**: "Meaning only", rerank off. Run. | "This is what plain vector search finds: is the release note in the top five?" |
| 0:45 | New chat, Mode: **Agent**. Ask again. Open **Show agent steps**. | "The agent plans two searches, one per part, and grades what it finds before answering." |
| 1:10 | Click each citation number. | "Both facts, each with the passage it came from." |

**Check before recording:** on this small corpus real embeddings often find both passages anyway
(meaning-only search reached 0.966 recall@5 in the [benchmark](../blog/what-i-measured.md)). If
"Meaning only" finds both, say so honestly and show the agent's plan as the point, or try "Which
plan carries a 99.99 percent uptime commitment, and what does the control plane itself target?"

## 2. Why did this passage rank first?

**The point:** every answer can be taken apart: what each search found, and what the reranker did.

**Question:** "What does error AUTH-4012 mean?"

| Time | Do | Say |
|---|---|---|
| 0:00 | Ask the question in Chat. | "An error code: exactly where meaning-based search is weak." |
| 0:15 | Click **[1]**: the document opens with the passage highlighted. | "The answer is tied to this sentence, not to a whole document." |
| 0:30 | **Inspect retrieval.** Point at the funnel: meaning, keywords, fused, reranked, kept. | "Two searches ran side by side, then their rankings were merged and reranked." |
| 0:50 | Point at the score bars for #1 and #2, and at which search ranked the Authentication page highest. | "The exact code is what keyword search is good at; the reranker then reads question and passage together." |
| 1:10 | **Try other settings**: "Meaning only", rerank off. Run. | "Without keywords, the code is just noise to the embedding. Here is how the order changes." |

## 3. A question it cannot answer

**The point:** when the documents are silent, Atlas says so instead of inventing an answer.

**Question:** "Is there a Singapore region?" The documents list three regions: Frankfurt, Virginia
and Mumbai. With `qwen2.5:3b` it replied "I couldn't find this in your documents" in the CI runs.

| Time | Do | Say |
|---|---|---|
| 0:00 | Ask the question. | "Something the documents never mention, phrased like something they should." |
| 0:15 | Point at the reply and the confidence chip. | "No made-up region. It says it couldn't find it." |
| 0:30 | Show the closest sources it lists. | "It shows what it did find: the regions page, so you can check for yourself." |
| 0:50 | Ask "Which regions are available?" | "Ask what is actually there and it answers, with the source." |
| 1:10 | Optional: the near-miss row of the evaluation report. | "We test this on purpose: questions that sound answerable but aren't." |
