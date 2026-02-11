# Repository Guidelines

## Project Structure & Module Organization
- `whisper_infer_without_pipeline.py` is the core CLI implementation: audio loading, ONNX Runtime session setup, long-form generation, and benchmarking output.
- `run.sh` provides the canonical invocation using `uv`.
- `audio/` contains input audio assets used for local runs.
- `results/benchmarks/` holds generated CSV/JSON summaries (and optional `.txt` transcripts when enabled).

## Build, Test, and Development Commands
- `./run.sh` runs the default transcription flow with preset flags.
- `uv run whisper_infer_without_pipeline.py --audio_dir audio --onnx_dir whisper-base-with-past --model_id openai/whisper-base --language en --task transcribe --max_new_tokens 128 --write_txt` runs the script directly with the same defaults.
- Ensure the ONNX directory contains `encoder_model.onnx`, `decoder_model.onnx`, and `decoder_with_past_model.onnx`.

## Coding Style & Naming Conventions
- Python code uses 4-space indentation and `snake_case` for functions/variables.
- Keep imports grouped as standard library, third-party, then local.
- Prefer small, single-purpose helper functions (e.g., audio loading, config creation, generation).
- Add type hints for public helpers where practical and keep docstrings short and action-oriented.

## Testing Guidelines
- There is no test suite checked into this repository yet.
- If you add tests, place them under `tests/` and use `pytest` (as referenced in the README). Example: `pytest -v --cov=.` once tests exist.

## Commit & Pull Request Guidelines
- Recent commits use short, imperative summaries like `Create README.md`. Keep messages concise and action-based.
- PRs should include a brief description, the command(s) run (e.g., `./run.sh`), and any updated benchmark artifacts if outputs changed.

## Security & Configuration Tips
- Treat audio inputs and transcripts as potentially sensitive; avoid committing private datasets.
- Generated results live under `results/`; remove or sanitize artifacts before sharing if needed.
