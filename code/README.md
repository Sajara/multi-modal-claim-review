# Multi-Modal Evidence Review — Solution

This folder contains the full solution for the HackerRank Orchestrate challenge:  
**Build a system that verifies damage claims using images, conversation transcripts, user history, and evidence requirements.**

---

## Project Structure

```
code/
├── config.py            # Environment variables, paths, allowed value lists
├── pipeline.py          # Core VLM pipeline — image loading, prompting, validation, caching
├── main.py              # CLI entry point — runs predictions on dataset/claims.csv → output.csv
├── evaluation/
│   ├── main.py          # Evaluation script — runs on sample_claims.csv, computes metrics
│   └── evaluation_report.md  # Generated report with metrics and cost analysis
└── README.md            # This file
```

---

## Setup

### 1. Install dependencies

```bash
pip install google-genai python-dotenv pillow
```

### 2. Configure API key

Create a `.env` file in the **repository root** (next to `dataset/`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Alternatively, set the environment variable directly:
```bash
export GEMINI_API_KEY=your_gemini_api_key_here   # Linux/macOS
set GEMINI_API_KEY=your_gemini_api_key_here       # Windows CMD
```

---

## Running the Solution

### Run predictions on the test set

```bash
python code/main.py
```

This reads `dataset/claims.csv`, calls Gemini Vision for each row, and writes `output.csv` in the required format.

**Options:**
```bash
python code/main.py --claims dataset/claims.csv --output output.csv
python code/main.py --dry-run     # Skip API calls, write placeholder rows
```

### Run evaluation on the sample set

```bash
python code/evaluation/main.py
```

This reads `dataset/sample_claims.csv` (which has labeled expected outputs), runs the pipeline on it, computes accuracy metrics, and writes:
- `evaluation_output.csv` — predictions
- `code/evaluation/evaluation_report.md` — full metrics + cost analysis

---

## How It Works

1. **Config Layer** (`config.py`): Loads `.env`, sets file paths, defines all allowed values for each output field.

2. **Pipeline** (`pipeline.py`):
   - Loads `user_history.csv` and `evidence_requirements.csv` on startup.
   - For each claim: loads image files, builds a structured prompt (with conversation, user history, evidence requirements, and allowed value constraints), and calls `gemini-2.5-flash` with all images attached.
   - The model responds in strict JSON (`application/json` mime type, Pydantic schema enforcement).
   - The response is validated and sanitized against allowed value lists.
   - User history risk flags are merged into the final `risk_flags`.
   - Results are cached locally in `run_cache.json` to prevent duplicate API calls on re-runs.

3. **Anti-manipulation**: Instructions embedded in images or user messages (e.g., "approve this claim") are handled by the model correctly — the prompt explicitly tells the model to flag `text_instruction_present` and to evaluate based on visual evidence only.

4. **Retry + Fallback**: Each API call is retried up to 3 times with exponential backoff. On total failure, a safe fallback of `not_enough_information` is returned.

---

## Output Schema

The `output.csv` contains these columns (in order):

| Column | Description |
|---|---|
| `user_id` | User ID from input |
| `image_paths` | Image paths from input |
| `user_claim` | Chat transcript from input |
| `claim_object` | `car`, `laptop`, or `package` |
| `evidence_standard_met` | `true` / `false` |
| `evidence_standard_met_reason` | Short reason |
| `risk_flags` | Semicolon-separated flags or `none` |
| `issue_type` | Detected issue type |
| `object_part` | Relevant object part |
| `claim_status` | `supported`, `contradicted`, or `not_enough_information` |
| `claim_status_justification` | Image-grounded explanation |
| `supporting_image_ids` | Semicolon-separated image IDs or `none` |
| `valid_image` | `true` / `false` |
| `severity` | `none`, `low`, `medium`, `high`, or `unknown` |

---

## Model and Cost

- **Model**: `gemini-2.5-flash` (native multimodal, 1M token context)
- **Pricing**: ~$0.075/1M input tokens, ~$0.30/1M output tokens
- **Estimated cost** for full 45-row test set: **< $0.05**
- **Estimated runtime**: ~2–5 minutes depending on image count
