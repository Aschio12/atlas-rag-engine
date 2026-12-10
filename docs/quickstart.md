# Quickstart

You need Docker with Compose 2.24 or newer.

```bash
git clone https://github.com/Aschio12/atlas-rag-engine
cd atlas-rag-engine
docker compose up
```

The first start downloads the container images and two small local models (`qwen2.5:3b` and
`nomic-embed-text`, about 2.2 GB), creates the database and loads a sample: twelve pages of
documentation for a made-up cloud product, with 73 golden questions about them. No API key is
needed.

When the `seed` container says `Demo ready`, open <http://localhost:3000> and sign in with
`demo@example.com` / `demo-pass-123`. Try:

- "What does error AUTH-4012 mean?"
- "Is there a Singapore region?" (the pages do not say, so it should not make one up)

A 3B model is chosen to fit a laptop. Use a larger one for real work
(`LLM_MODEL=llama3.1:8b docker compose up`). `qwen2.5:1.5b` is lighter, but in testing it left out
the citations and got a refund question wrong.

## Without any model

Nothing to download and much less memory. Answers are canned text with citations, and search ranks
by shared words, so this shows how Atlas works rather than how well.

```bash
docker compose -f docker-compose.yml -f docker-compose.fake.yml up
```

## Other models

| To use | Set (in the shell or `.env`) |
|---|---|
| an Ollama already on this machine | `OLLAMA_URL=http://host.docker.internal:11434` |
| OpenAI or a compatible server | `LLM_PROVIDER=openai LLM_MODEL= EMBED_PROVIDER=openai EMBED_MODEL= OPENAI_API_KEY=...` |
| Anthropic for answers | `LLM_PROVIDER=anthropic LLM_MODEL= ANTHROPIC_API_KEY=...` |

Embeddings are fixed per collection: after changing the embedding model, re-index the collection.

## Stop and start over

```bash
docker compose down        # keeps your data
docker compose down -v     # deletes it, including the downloaded models
```

The demo only listens on your own machine and its password is public. To put Atlas where others can
reach it, follow [Deploy on a server](guides/deploy.md).
