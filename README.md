# AI Agents Kaggle Regression Starter

A small but solid project for a tabular Kaggle regression competition.

It:
- reads `train.csv`, `test.csv`, `sample_submission.csv`
- asks an LLM for a short data-analysis plan when OpenRouter is configured
- engineers date/text/categorical features
- compares a small set of regression baselines with CV MSE
- trains the best model on full data
- writes `submission.csv`

## Expected files in the repository root

Put these files next to `main.py`:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

The code expects the target column to be named `target`, and the ID column to be `_id`.

## Tokens you need

### 1) Kaggle token
Needed only for downloading/submitting from the Kaggle API on your machine.

Get it from Kaggle account settings → API → create new token. That downloads `kaggle.json`.

Typical locations:
- macOS / Linux: `~/.kaggle/kaggle.json`
- Windows: `C:\Users\<you>\.kaggle\kaggle.json`

Alternatively set:
- `KAGGLE_USERNAME`
- `KAGGLE_KEY`

### 2) OpenRouter token
Needed only if you want the LLM-driven `DataAgent`.

Create an API key in OpenRouter and set:
- `OPENROUTER_API_KEY`
- `OPENROUTER_MODEL`

OpenRouter authenticates with Bearer tokens and works with the OpenAI SDK via its base URL.

### 3) Hugging Face token
Optional. Only needed if you later want to pull datasets/models from HF Hub or use HF tools.

Create a user access token in Hugging Face settings and set:
- `HF_TOKEN`

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env
python main.py
```

## Kaggle submission

After `submission.csv` is created:

```bash
kaggle competitions submit -c mws-ai-agents-2026 -f submission.csv -m "baseline agentic regression"
```

## Notes

- If `OPENROUTER_API_KEY` is missing, the project still runs with a deterministic heuristic data plan.
- The project does not require Hugging Face for the core pipeline.
- The code is written to be easy to extend with extra agents or stronger models later.
