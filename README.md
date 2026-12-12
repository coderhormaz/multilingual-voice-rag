# Multilingual Voice RAG

Multilingual Voice RAG (codename SIGNAL) is a voice question-answering app that transcribes a spoken question, searches a multilingual passage index, and returns an answer taken from the retrieved text. If the evidence is too weak, it replies `NO SIGNAL` instead of guessing. It uses Sarvam streaming speech-to-text, multilingual E5 embeddings, Qdrant hybrid search, FastAPI and Next.js, and is aimed at developers working on retrieval-augmented generation for Indian languages.

## Features

- **Voice input:** the browser records 16 kHz mono PCM with an `AudioWorklet` and streams it to Sarvam through the backend. Recording stops by itself when Sarvam reports the end of speech, and the transcript is submitted automatically. You can also type or edit the question.
- **Hybrid retrieval:** dense vectors (`intfloat/multilingual-e5-small` on ONNX Runtime) and sparse keyword vectors are combined in Qdrant with Reciprocal Rank Fusion.
- **Evidence-only answers:** the default generator is extractive. It picks the two best-matching sentences from the top passages, with no language model call.
- **Abstention:** weak retrieval, unsupported answers, unsafe requests and timeouts return `NO SIGNAL` with a reason.
- **Seven chunking strategies:** native passage, fixed 128, 256 and 512 tokens, sentence window, semantic, and parent-child.
- **Chunking Lab:** runs one query against six retrieval modes and shows the results side by side.
- **Trace view:** every answer comes with its sources, confidence, pipeline stages and per-stage latency.
- **Benchmarks:** scripts for retrieval quality, text latency and full voice latency, with a page that displays the saved results.

## How it works

```mermaid
flowchart LR
    A[Microphone] --> B[Sarvam streaming STT]
    B --> C[Detect language by script]
    C --> D[Qdrant dense and sparse search]
    D --> E{Confidence at least 0.42?}
    E -->|no| N[NO SIGNAL]
    E -->|yes| F[Extractive answer]
    F --> G{Word overlap with sources at least 0.62?}
    G -->|no| N
    G -->|yes| H[Answer with sources]
```

- **Confidence** is based on dense similarity above a 0.72 floor or on how many query terms appear in the passage, weighted towards the top result.
- **Grounding check** measures how many of the answer's words appear in the retrieved passages.
- **Retries and limits:** retrieval is retried once, each request has an 8 second deadline, and each client is limited to 30 HTTP requests per minute.
- **Optional LLM:** if you configure an OpenAI-compatible endpoint, it writes the answer from the same evidence. Instruction-like lines in passages are removed before they are sent to it, and the grounding check still applies.

### Languages and corpus

The index is built from the [AI4Bharat MSMARCO-XI](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI) dataset. The indexer supports 14 languages plus the paired English passages:

Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Nepali, Odia, Punjabi, Sanskrit, Tamil, Telugu and Urdu.

By default it takes 400 training examples per language and 300 validation queries spread across languages. It removes duplicate passages, embeds identical chunks only once, and reduces the sample if the total would pass 600,000 points. Telugu uses the validation file for both parts because the dataset has no Telugu training file.

## Tech stack

| Part | Technology |
| --- | --- |
| Speech-to-text | Sarvam streaming API (`saaras:v4`, code-mixed mode) |
| Embeddings | `intfloat/multilingual-e5-small`, ONNX Runtime on CPU |
| Vector database | Qdrant (Cloud, Docker or local file mode) |
| Backend | Python 3.11+, FastAPI, Pydantic, websockets |
| Frontend | Next.js 16.5, React 19.2, TypeScript, Framer Motion |
| Tests | pytest, Vitest |

## Getting started

You need Python 3.11 or later, Node.js 20.9 or later, and a [Sarvam](https://www.sarvam.ai) API key. A Qdrant Cloud cluster is recommended for the full index.

### 1. Install

```bash
git clone https://github.com/coderhormaz/multilingual-voice-rag.git
cd multilingual-voice-rag
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e "backend[dev,retrieval]"
npm --prefix frontend install
```

### 2. Configure

Create a `.env` file in the project root.

| Variable | Purpose | Required |
| --- | --- | --- |
| `SARVAM_API_KEY` | Speech-to-text. The web UI stays locked without it | Yes |
| `QDRANT_URL`, `QDRANT_API_KEY` | Remote Qdrant cluster | For the full index |
| `GENERATION_BASE_URL`, `GENERATION_API_KEY`, `GENERATION_MODEL` | OpenAI-compatible model instead of extractive answers | No |
| `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_API_WS_URL` | Backend URLs for the frontend, set in `frontend/.env.local`. Default to port 8000 on localhost | No |

Thresholds, timeouts, model names and the rate limit can also be overridden. See `backend/app/config.py`.

### 3. Build an index

The vector data is not stored in the repository, so build an index before the first run. For a small local Hindi index:

```bash
cd backend
python scripts/index_msmarco_xi.py --allow-local --languages hi --train-examples-per-language 20 --validation-queries 20
cd ..
```

For all 14 languages on the cluster set in `QDRANT_URL`, check the size first and then build:

```bash
cd backend
python scripts/index_msmarco_xi.py --preflight-only
python scripts/index_msmarco_xi.py --recreate
cd ..
```

The script checks the final point count before it updates `backend/data/index_manifest.json`, so a failed build does not replace a working index.

### 4. Run

```bash
npm run dev
```

This starts FastAPI on port 8000 and Next.js on port 3000. Open `http://localhost:3000`. Browsers only allow microphone access on localhost or HTTPS. Pipeline status is at `http://localhost:8000/readyz`.

### Tests

```bash
python -m pytest backend -q
npm --prefix frontend run test
```

The backend tests cover chunking, hybrid retrieval against a local Qdrant index, abstention, guardrails, Sarvam message handling and latency accounting.

## Benchmarks

| Run | Scope | Result |
| --- | --- | --- |
| [`benchmarks/latest.json`](benchmarks/latest.json) | 20 Hindi text queries on an earlier 5,276-chunk index, speech-to-text not included | P50 29 ms, P100 34 ms from query to answer |
| [`benchmarks/voice-latest.json`](benchmarks/voice-latest.json) | Full voice pipeline | Not run yet |

The retrieval scores in the first file come from only 6 labelled queries, so they are too small a sample to draw conclusions from. The goal for the voice benchmark is under 200 ms from the end of speech to the answer. That has not been measured.

To run them, from the `backend` folder:

```bash
python scripts/benchmark.py                                      # 300 text queries
python scripts/generate_voice_fixtures.py                        # test audio in 10 languages via Sarvam TTS
python scripts/benchmark_voice.py --samples 100 --warmups 20     # needs the app running
```

## Project structure

```
backend/app/
  main.py          API routes, rate limit, readiness
  harness.py       Pipeline steps, deadlines and abstention
  retrieval.py     Hybrid search and scoring
  generation.py    Extractive answers and grounding score
  guardrails.py    Safety patterns, confidence, evidence cleaning
  chunking.py      Chunking strategies
  stt.py           Sarvam WebSocket proxy
backend/scripts/   Indexing and benchmark scripts
frontend/app/      Console, Chunking Lab, Benchmarks and Architecture pages
benchmarks/        Saved benchmark results
docker-compose.yml Qdrant, backend and frontend containers
```

## Limitations

- A fresh clone cannot answer questions until an index is built. The saved manifest describes an older local Hindi index whose data is not in the repository.
- The web UI detects language from the script only. Marathi, Nepali and Sanskrit questions are treated as Hindi, Assamese as Bengali, and Latin-script questions as English.
- Answers are quoted sentences, not rewritten summaries, unless an LLM is configured.
- The grounding check compares words, not meaning, and the unsafe-request filter is a short English pattern list.
- Answers cover only the sampled MSMARCO-XI passages, not general knowledge.
- There is no spoken reply.

## Possible improvements

- Add a language picker, or use the language detected by the speech service, so languages that share a script are searched correctly.
- Allow cross-language retrieval instead of filtering to one language.
- Replace word overlap with a multilingual entailment model for grounding.
- Run and publish the 300-query and voice benchmarks on the full index.
- Offer a small prebuilt index so the app can be tried without indexing.
- Allow typed questions when no Sarvam key is set.

## License

No licence has been added yet.

## Author

Built by [Hormaz Daruwala](https://hormazdaruwala.com) ([@coderhormaz](https://github.com/coderhormaz)).
