# Multilingual Voice RAG

Speak a question in any of 14 languages and get a grounded answer from retrieved evidence - or an honest abstention when the evidence can't support one.

The system is codenamed SIGNAL. It implements the complete pipeline:

```text
Microphone → Sarvam streaming STT → dense+sparse Qdrant retrieval
           → grounded extractive answer → support check or abstention
```

It uses the official [AI4Bharat MSMARCO-XI](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI) dataset, seven chunking strategies, multilingual E5 ONNX embeddings, Qdrant hybrid retrieval, a typed FastAPI harness, and fail-closed guardrails.

## What is built

| Component | State |
|---|---|
| End-to-end application | Implemented and locally runnable |
| Voice auto-stop | Implemented using Sarvam `END_SPEECH` plus browser audio cleanup |
| Schema-v2 multilingual Cloud indexer | Implemented and integration-tested |
| Final corpus target | 14 languages, 400 train rows/language, 300 balanced validation queries |
| Capacity guard | Hard 600,000-point cap with balanced proportional reduction |
| Typed benchmark harness | 300 validation queries by default |
| Full voice benchmark harness | 100 Sarvam TTS fixtures, 20 excluded warmups |
| Checked-in fallback index | Existing v1, 20 Hindi validation examples, 5,276 chunks |
| Final Cloud build and measured voice result | Requires `QDRANT_URL` and `QDRANT_API_KEY` |

The existing working v1 index is deliberately preserved. The v2 builder uses a separate `{QDRANT_COLLECTION}-v2` collection and replaces [`backend/data/index_manifest.json`](backend/data/index_manifest.json) only after the expected Qdrant point count is verified. A failed build cannot switch the application to a partial index.

The checked-in [`benchmarks/latest.json`](benchmarks/latest.json) is the earlier 20-query **online RAG** run. It is not presented as full voice latency. [`benchmarks/voice-latest.json`](benchmarks/voice-latest.json) stays `not_run` until a real public-API voice benchmark completes.

## What the 200 ms target means

Corpus chunking and embedding are offline ingestion work; rebuilding a multilingual vector database on every spoken query would be neither RAG serving nor technically capable of a 200 ms bound. The online requirement is measured in two explicit ways:

- `online_rag`: finalized transcript → grounded answer;
- `speech_end_to_answer`: last voiced audio frame sent → final grounded answer, including Sarvam finalization, API transport, retrieval, generation, and grounding.

The latency target is `speech_end_to_answer.p100 < 200 ms` across 100 measured voice queries, after 20 warmups. The benchmark reports P50, P70, P100, average, minimum, and maximum. It never turns an unmeasured target into a claimed result.

## Corpus design

The final index is a balanced, bounded representative corpus rather than the entire 55.6 GB dataset. The corpus is built on MSMARCO-XI; it does not require training a model or indexing every row.

Default selection:

- all 14 available languages: `as bn gu hi kn ml mr ne or pa sa ta te ur`;
- 400 streamed train examples per language;
- 300 validation queries distributed evenly across languages;
- translated passages plus paired English passages;
- stable passage/chunk IDs and global duplicate-passage elimination;
- query text, answers, relevance labels, and query IDs excluded from searchable payloads;
- Telugu uses its validation shard as the documented fallback because the live repository has no Telugu train Parquet file.

The builder performs an exact preflight. If seven-strategy output would exceed 600,000 unique Qdrant points, it reduces every language's train allocation by the same proportion and preflights again.

## Chunking strategy

Each passage is processed with all seven strategies:

| Strategy | Behavior |
|---|---|
| Native | Preserves the dataset passage boundary |
| Fixed 128 | 128 tokens with 24-token overlap |
| Fixed 256 | 256 tokens with 48-token overlap |
| Fixed 512 | 512 tokens with 96-token overlap |
| Sentence window | A sentence with adjacent-sentence context |
| Semantic | Splits at low lexical/topic-continuity boundaries |
| Parent–child | Retrieves 96-token children but returns the full parent |

When multiple strategies produce the same representation for a passage, it is embedded once and stores a `strategies` metadata array. This keeps all strategy comparisons while avoiding wasteful duplicate vectors.

## Low-latency retrieval

Schema-v2 stores one unified Qdrant collection with two named vectors:

- `dense`: `intfloat/multilingual-e5-small`, warm ONNX int8 inference;
- `lexical`: deterministic Unicode sparse terms with Qdrant IDF weighting.

One Qdrant batch request performs server-side dense+sparse RRF and retrieves the dense/sparse ranks needed for analytics. Language and selected chunk strategy are payload filters. Passage-level deduplication happens before evidence reaches the answer generator.

The default generator is local, extractive, and evidence-only. This avoids remote LLM latency and makes grounding deterministic. An optional OpenAI-compatible generator remains behind the same harness contract.

## Voice behavior

The browser records 16 kHz mono PCM with an `AudioWorklet`. High-frequency audio and timing state live in refs, avoiding render work per audio frame. When Sarvam emits `END_SPEECH`, the recorder:

1. stops and releases the microphone;
2. flushes Sarvam;
3. accepts the final transcript once;
4. automatically submits the transcript to RAG;
5. attaches last-voiced-frame → transcript timing to the RAG trace.

A manual stop remains available as a recovery control. There is no spoken talkback in the answer path because the point is a returned answer, not text-to-speech output. Sarvam TTS is used only to create reproducible voice benchmark fixtures for its ten supported Indic languages.

## Harness and guardrails

The FastAPI orchestration layer provides typed inputs/outputs, explicit pipeline states, one bounded retrieval retry, deadlines, cancellation, SSE progress, trace IDs, error normalization, rate limiting, source attribution, and stage latency telemetry.

The pipeline abstains with `NO SIGNAL` when:

- the request is unsafe;
- retrieval confidence or lexical support is weak;
- the selected evidence cannot support an answer;
- generated content fails the grounding check;
- a provider or pipeline deadline fails.

Retrieved passages are untrusted data. Instruction-like passage content is stripped, and no answer is allowed solely from model memory.

## Configure and run

Prerequisites: Python 3.11+, Node.js 20+, a Sarvam key, and a Qdrant Cloud free-tier cluster for the final corpus.

```powershell
Copy-Item .env.example .env
# Set SARVAM_API_KEY, QDRANT_URL, and QDRANT_API_KEY in .env

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e "backend[dev,retrieval]"
npm --prefix frontend install
```

The app can immediately run against the preserved local v1 index:

```powershell
npm run dev
```

Open `http://localhost:3000`. Microphone capture requires localhost or HTTPS. Readiness is at `http://localhost:8000/readyz`.

## Build the final v2 index

First inspect the exact selected-example, passage, and point counts without modifying Qdrant or the manifest:

```powershell
cd backend
..\.venv\Scripts\python.exe scripts\index_msmarco_xi.py --preflight-only
```

Then build the separate Cloud collection:

```powershell
..\.venv\Scripts\python.exe scripts\index_msmarco_xi.py --recreate
cd ..
```

Defaults are all 14 languages, 400 train examples/language, 300 balanced validation queries, 256-vector batches, and a 600,000-point ceiling. Use `--allow-local` only for a small development build. `QDRANT_PREFER_GRPC=true` is optional when the cluster's gRPC endpoint is reachable; HTTP batch retrieval remains the reliable default.

## Reproduce the benchmarks

Run the 300-query balanced text benchmark:

```powershell
cd backend
..\.venv\Scripts\python.exe scripts\benchmark.py
cd ..
```

Generate 100 Sarvam Bulbul v3 fixtures across `hi bn ta te gu kn ml mr pa or`:

```powershell
cd backend
..\.venv\Scripts\python.exe scripts\generate_voice_fixtures.py
cd ..
```

With `npm run dev` running, exercise the real WebSocket and public RAG API:

```powershell
cd backend
..\.venv\Scripts\python.exe scripts\benchmark_voice.py --samples 100 --warmups 20
cd ..
```

The voice script streams every WAV in real time, transcribes through Sarvam, calls `/api/v1/rag/query`, measures from the last voiced frame, computes CER and grounded rate, and atomically writes `benchmarks/voice-latest.json`. The UI reads both benchmark artifacts through separate API endpoints.

## Verify

```powershell
.\.venv\Scripts\python.exe -m pytest backend -q
.\.venv\Scripts\python.exe -m ruff check backend
npm --prefix frontend run lint
npm --prefix frontend run test
npm --prefix frontend run build
```

Backend tests include real local-Qdrant schema-v1 and schema-v2 paths, dense+sparse RRF retrieval, the Cat-in-the-Hat regression, chunk-strategy deduplication, guardrails, Sarvam event normalization, and voice latency accounting.

## What is and isn't claimed

- The old 20-example index is a working fallback, not the final evaluation corpus.
- No final Cloud corpus count is claimed until preflight/build completes with credentials.
- No sub-200 ms voice result is claimed until the 100-query voice artifact is `complete` and `target_met` is `true`.
- Offline indexing time is reported separately from online query latency.
- Talkback is intentionally out of scope; voice input and automatic answer return are fully implemented.

**Less noise. More signal.**
