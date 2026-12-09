# Atlas

Atlas answers questions from your documents and shows where each answer came from. It is a
multi-workspace RAG platform: hybrid retrieval, reranking, a knowledge graph, an agent for
multi-step questions, cited answers that abstain when the documents are silent, and an evaluation
harness that gates changes in CI.

Two repositories:

| | |
|---|---|
| [atlas-rag-engine](https://github.com/Aschio12/atlas-rag-engine) | the API (Python, FastAPI) |
| [atlas-rag-studio](https://github.com/Aschio12/atlas-rag-studio) | the web app (Next.js) |

- [Quickstart](quickstart.md): one command, sample data, no API keys
- [Architecture](architecture.md): the parts and how a question travels through them
- [Deploy on a server](guides/deploy.md)
- [API reference](api-reference.md)
- [Decisions](adr/index.md): why it is built this way

!!! note "What has and has not been measured"
    Retrieval and answers have been measured with real local models on a small suite (12 pages,
    73 questions): see [What I measured](blog/what-i-measured.md). The CI gate uses deterministic
    stand-in models, which catch regressions but say nothing about answer quality.
