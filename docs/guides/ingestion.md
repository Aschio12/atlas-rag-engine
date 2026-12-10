# Ingestion

```
upload / text / URL / website / GitHub
        └─> validate + dedupe ─> blob store ─> job queue ─> worker
              parse ─> chunk ─> enrich ─> embed ─> index ─> ready
                                           │          └─ verify, then drop the previous generation
                                           └─ dense + sparse vectors, payload, question points
```

* **Safe by default.** File type is decided from the bytes (an `.exe` renamed `.pdf` is rejected), size is capped while reading, identical content in a collection is rejected with the existing document id, originals are served only as attachments, and ZIP/XML bombs and XXE are blocked for Office files.
* **URL ingestion is SSRF-guarded.** Only http(s); every resolved address must be public (no loopback, private, link-local or cloud-metadata ranges); redirects are re-checked at each hop; body size and time are capped. Set `ALLOW_PRIVATE_URLS=true` only for local development. The connection goes to the address that was checked, so a DNS answer cannot change in between.
* **Durable queue, no extra service.** Jobs live in the database with a lease: a crashed worker's job is picked up again, retries use exponential backoff, and a permanently bad file fails fast with a message you can show a user. It works on SQLite and Postgres and is safe with several workers. Stages report progress, so the live event stream moves smoothly through embedding.
* **Parsers that keep structure.** Headings, page/slide numbers, lists, tables (`cell | cell` rows), PDF multi-column reading order, hyphenation repair, removal of repeated page headers/footers, speaker notes, CSV rows labelled by column, source code with its language. Scanned PDFs use Tesseract if installed (`pip install .[ocr]` plus the `tesseract` binary, or `docker build --build-arg WITH_OCR=true .`); otherwise those pages are skipped with a warning.
* **One coordinate system.** All offsets (headings, pages, every chunk and every future citation) index the single normalised text returned by `.../parsed`.

## Enrichment

Each searchable chunk gets metadata stored with it and returned by the chunk API:

| Field | How | Cost |
|---|---|---|
| `language` | Script detection plus function-word profiles for ten Latin-script languages; no guess beats a wrong guess | free, offline |
| `keywords` | TF-IDF across the document's own chunks, phrases preferred, stopwords and numbers excluded | free, offline |
| `summary` | LLM, one sentence (opt-in `summaries`) | one LLM call per chunk |
| `questions` | LLM, questions the chunk answers (opt-in `questions`); each becomes its own vector so user questions match them directly | same call |

LLM enrichment has bounded concurrency, strict JSON validation (junk, duplicates and non-questions are dropped), a per-document cap (`max_chunks`), per-chunk failure tolerance, and retries when the provider is down.

## Embedding and indexing

Each chunk is one vector-store point whose id is the chunk id: a **dense** vector from the collection's own embedding model plus a **sparse** BM25-style vector (term-frequency weights, accent-folded and lightly stemmed; Qdrant supplies inverse document frequency with its `idf` modifier). The payload carries workspace, collection, document, chunk, parent, page, character offsets, heading path, language and title, so retrieval can filter by tenant and cite exactly. Since Phase 3 it also carries the document's source type, source id, file type, creation time (Unix seconds) and user-defined attributes; documents indexed before that lack these fields until re-indexed (`POST .../reindex`), and filters on them skip such documents. Hypothetical questions are extra points that lead back to their chunk; parent chunks (parent-child) are stored but not indexed. Text is not duplicated into the vector store: the database stays the source of truth.

Every indexing run has a fresh `index_version`. The index stage verifies the run is complete and only then deletes the document's older points, so a document never disappears from search while it is re-indexed, and a retry cannot duplicate anything.

## Sources

* **Website**: `sitemap` mode reads `sitemap.xml` (indexes, gzip, `robots.txt` hints) and `links` mode follows in-scope links to a depth limit. It stays on the starting host and folder, honours include/exclude globs, **always obeys robots.txt** (including Crawl-delay; a forbidden or failing robots.txt means no crawl), paces requests, caps pages (`max_pages`, at most 500) and uses the SSRF-safe fetcher.
* **GitHub**: docs and source files of a repository, pinned to one commit, with vendored/built/lock files skipped, folder/extension filters, a file cap that keeps README and docs first, and blob-SHA checks so unchanged files are not downloaded again. `GITHUB_TOKEN` (optional) unlocks private repositories and a higher rate limit.
* **Re-sync**: new items are added, changed ones are updated in place and re-ingested, unchanged ones cost nothing, and items that vanished are removed (with their vectors and files), but only after a complete, failure-free listing. Not built: Google Drive, Notion, Slack exports (stretch goals).

## Re-indexing and deletion

* Changing a collection's strategy, chunk sizes, enrichment or embedding model is only possible through `POST .../reindex`, which saves the settings and rebuilds every document from its stored text. Old vectors stay searchable until each document's new ones are complete; only an embedding-model change drops the index first (vectors from two models cannot share one), so search for that collection is partial until the jobs finish. Watch `GET .../index`.
* Deleting a document, collection, source (with `delete_documents=true`) or workspace removes its vectors first, then its rows, then its files. If the vector store is down the delete fails with a 502 and nothing is orphaned. `app.ingest.purge` has hooks so the Phase 5 knowledge graph can register its own cleanup.

## Limitations

DOCX has no page numbers (Word paginates at render time); text boxes and footnotes in DOCX are not read; PDF tables without ruling lines are read as text. The Qdrant adapter is verified against a real server only in CI, not on the author's machine (Docker Hub was unreachable there).

## Chunking strategies

Every chunker works on character spans of the single parsed text, so each chunk is an exact slice of it (`text[char_start:char_end]`): citations can highlight the precise passage and no text is ever lost or rewritten. Sizes are estimated tokens and set per collection (`target_tokens`, `overlap_tokens`, `max_tokens`, ...).

| Strategy | What it does | Use it when | Cost |
|---|---|---|---|
| `fixed` | Sliding window with overlap; cuts snap to whitespace | A baseline to compare against | none |
| `recursive` (default) | Splits by section, paragraph, line, sentence, word; merges up to the target; keeps a heading with its text, never strands one, overlaps whole sentences without crossing sections, keeps table rows and list items whole | Most documents | none |
| `semantic` | Embeds sentences and cuts where the topic shifts (distance above a percentile), within size limits | Long mixed-topic text | one embedding per sentence |
| `parent_child` | Small child chunks are searched; each points at a large parent chunk used as answer context | Answers that need surrounding context | none (more rows) |
| `contextual` | An LLM writes a short situating sentence per chunk, embedded with the passage; the document is a cached prompt prefix, calls are capped by `context_max_chunks`, failures degrade gracefully | Ambiguous chunks ("revenue grew 3%" of whom?) | one LLM call per chunk (cached prefix) |

Which one is best on *your* data is an empirical question: the [evaluation harness](evaluation.md) measures it.
