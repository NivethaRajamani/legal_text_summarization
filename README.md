# Precis: legal document summariser

Technical assessment SA-NLP-2026-014 (Synthra AI): a text summarisation system for legal and compliance documents.

* **Model:** pretrained `facebook/bart-large-cnn` (Transformer encoder-decoder), loaded from the folder saved by the Colab notebook. **No fine-tuning.**
* **Backend:** FastAPI. **UI:** a single page served by the same app, with a pipeline inspector for the explanation video.
* **Safety layer:** a faithfulness guard that removes summary sentences containing numbers that are not in the source, and reports unsupported names.

## Why BART (short version)
In the notebook comparison on BillSum (100 test documents), pretrained BART-large-CNN scored best (ROUGE-L 0.263 truncating at 1,024 tokens) against a pretrained legal LED checkpoint (0.190, off-topic output) and BART with chunk-and-merge (0.211, over-compressed). The comparison could not test documents over 4,000 tokens, so LED's long-context advantage was never measured. Report that honestly.

## Project layout
```
legal_text_summarization/
  app/
    main.py              FastAPI app factory, static files
    config.py            settings (env-overridable)
    schemas.py           request / response models
    api/routes.py        /api endpoints
    core/
      preprocessing.py   cleaning, UTF-8 upload decoding
      model_loader.py    loads the saved BART model (lazy torch import)
      summarizer.py      routing, generation, chunk-and-merge, guard
      guard.py           grounding check + sentence guard
      inspector.py       stage-by-stage dry run for the video
      samples.py         sample contract
    static/              index.html, css/styles.css, js/app.js
  models/                put bart_large_cnn_pretrained/ here
  scripts/               download_model.py, evaluate.py
  tests/                 pytest suite (no model needed)
  run.py  requirements.txt  requirements-dev.txt  .env.example
```

## Setup (Windows PowerShell)
```powershell
cd "D:\AI Journey\AI\NLP\Practice_Projects\legal_text_summarization"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
the app downloads `facebook/bart-large-cnn` from the Hugging Face Hub on first start (about 1.6 GB) and tells you in the log. `python scripts/download_model.py` saves that download into `models\` for reuse.

## Run
```powershell
python run.py
# or: uvicorn app.main:app --port 8000
```
Open http://127.0.0.1:8000 (API docs: http://127.0.0.1:8000/docs). The first start loads the model, which takes a little while.

On a CPU, a summary takes several seconds, and "Whole document" mode on long inputs can take a minute or more. To speed it up: `$env:NUM_BEAMS = "2"` before starting.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Is the model loaded? |
| GET | `/api/model-info` | Model name, device, parameters |
| GET | `/api/sample` | Sample contract text |
| POST | `/api/summarize` | JSON: `text`, `long_mode` (`truncate` or `chunk`), `guard`, `compression` (0.03 to 0.6, optional) |
| POST | `/api/summarize-file` | Same, with a UTF-8 `.txt` upload |
| POST | `/api/dry-run` | Tokens, architecture, attention heat map, first decoding steps |

```powershell
$body = @{ text = "This agreement is entered into by Contoso Ltd and Northwind Inc. Contoso pays 12,500 dollars monthly."; guard = $true } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/summarize -Method Post -ContentType "application/json" -Body $body
```

## Tests and evaluation
```powershell
pip install -r requirements-dev.txt
pytest                                   # logic, guard, API (stubbed model)
python scripts/evaluate.py --n 50        # ROUGE + grounding on BillSum (needs the model and internet)
```

## How it meets the brief
| Brief | Where |
|---|---|
| 4.1 Variable input length, stated compression | Adaptive target: 40% (under 400 tokens), 25% (to 1,500), 12% (longer); the reference median is about 11%. Manual override in the UI. |
| 4.2 Encoder-decoder, self-attention, multi-head, positional encoding, transfer learning | BART-large-CNN (12+12 layers, 16 heads, learned positional embeddings), pretrained and unmodified. Shown live in the Pipeline inspector. |
| 4.3 End-to-end, no templates | `Summarizer.summarize`: clean, tokenise, route, generate, guard |
| 4.4 Faithfulness | `core/guard.py` (numbers, dates, amounts removed if unsupported; names reported) |
| 4.5 ROUGE, fluency | `scripts/evaluate.py` and the Colab notebook results |
| 4.6 Generalisation | Zero-shot on BillSum (US Congress and California), no tuning to it |
| 5 UTF-8 in and out | `/api/summarize-file`, textarea, download as UTF-8 |
| 7 Explanation video, dry run | The Pipeline inspector tab |

## Known limitations (say these in the video)
* BART reads 1,024 tokens. The default mode ignores the rest of a longer document, and the UI warns when that happens. Chunk-and-merge covers everything but compresses harder and can drop or distort detail.
* `bart-large-cnn` is trained on news, not legal text. It tends to copy sentences, which helps ROUGE and grounding but is not true legal abstraction.
* The guard checks that numbers and names *appear* in the source. It cannot tell whether they are used correctly, and a spelled-out number will not match a digit.
* Pretrained only. Fine-tuning on legal summaries (for example with LED for long documents) is the obvious next step.

## Suggested video flow
1. Summarise tab: load the sample contract, run it, click a green number to jump to the source.
2. Switch the guard off and on to show removed sentences.
3. Pipeline inspector: walk through tokens, architecture, attention heat map, and decoder candidates.
4. Close with the comparison table and the limitations above.
