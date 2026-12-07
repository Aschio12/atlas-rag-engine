# Demo video: script and shot list

Two and a half minutes, screen capture with a voiceover. It strings the three
[demo scripts](demo-scripts.md) together with a short opening and close. Record it against
`docker compose up` (real local models), not the stand-in models.

## Before recording

- Start the demo and ask each question once, so the models are loaded and nothing is slow on camera.
- Browser at 1280 x 800, zoom 110 %, light theme, no other tabs or bookmarks bar.
- Run through the three questions once: a small model words its answers differently each time.
- Record the screen and the voice separately if you can; the voice is easier to redo.

## Script

| Time | On screen | Voiceover |
|---|---|---|
| 0:00 | Studio home, the Kestrel demo workspace | "This is Atlas, a RAG platform I built: you give it documents, it answers questions about them, and it shows exactly where every answer came from." |
| 0:12 | The project page, twelve documents ready | "Here it has twelve pages of documentation for a made-up cloud product, already split, embedded and indexed." |
| 0:20 | Demo 1: the two-part question | (Demo script 1, shortened to 45 seconds) |
| 1:05 | Demo 2: the retrieval inspector | (Demo script 2, shortened to 40 seconds) |
| 1:45 | Demo 3: the question it cannot answer | (Demo script 3, shortened to 25 seconds) |
| 2:10 | The evaluation table in the docs site | "Every change is measured against 73 golden questions, and CI fails a change that makes retrieval worse." |
| 2:20 | The GitHub repository and `docker compose up` | "It is open source and runs on a laptop with one command, no API keys. Links are below." |

## After

Upload it to YouTube as unlisted or public, then add the link and a thumbnail to the top of the
README:

```markdown
[![Atlas in two minutes](docs/images/video-thumbnail.png)](https://www.youtube.com/watch?v=...)
```
