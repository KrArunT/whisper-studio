# Whisper ONNX Java Inference Engine

Java-based Whisper transcription runner using ONNX Runtime, with both CLI and GUI execution paths.

![alt text](image.png)

## What This Repository Does
- Runs Whisper encoder/decoder ONNX models without HuggingFace pipeline wrappers.
- Supports batch transcription from `audio/` (WAV, FLAC, MP3).
- Produces benchmark artifacts (CSV + JSON + summary JSON).
- Provides a desktop GUI for interactive transcription, playback, live transcript view, and transcript export.

## Project Layout
- `src/main/java/WhisperInferWithoutPipeline.java`: core inference orchestration, model execution, tokenization, long-form segmentation.
- `src/main/java/AudioPlaybackController.java`: playback backend with Java Sound + external player fallback.
- `src/main/java/ResultsIO.java`: CSV/JSON read-write utilities.
- `src/main/java/ResultRow.java`: per-file output model.
- `src/main/java/GradientPanel.java`: reusable gradient Swing panel.
- `src/main/java/GuiHelp.java`: centralized GUI help text.
- `run_java.sh`: non-GUI benchmark/transcription launcher.
- `run_gui.sh`: GUI launcher.
- `GUI_HELP.md`: GUI usage notes.
- `docs/man/`: manual pages for CLI and scripts.

## Requirements
- Java 11+
- Maven 3.8+
- ONNX model directory containing:
  - `encoder_model.onnx`
  - `decoder_model.onnx`
  - `decoder_with_past_model.onnx` (optional but recommended)
- Tokenizer/model assets (`tokenizer.json` or `vocab.json`, `tokenizer_config.json`, etc.)

## Build
```bash
mvn -q -DskipTests package
```

## Run (CLI)
```bash
./run_java.sh --cli
```

`run_java.sh` environment knobs:
- `ONNX_DIR` (default: `whisper-base-with-past`)
- `MODEL_DIR` (default: `ONNX_DIR`)
- `AUDIO_DIR` (default: `audio`)
- `DISCOVERY_BEST_JSON` (default: `discovery_best.json` when present)
- `NO_TIMESTAMPS_TOKEN` (`1` by default)
- `COMPARE_WITH` (optional)
- `FORCE_MATCH` (`0` by default)
- `APP_MODE` (`cli` or `gui`, default `cli`)

## Run (GUI)
```bash
./run_java.sh --gui
```

`run_gui.sh` remains available as a wrapper and forwards to `./run_java.sh --gui`.

GUI capabilities:
- Benchmark mode and transcription-only mode.
- Stop current run.
- Live per-file transcript updates.
- Runtime config editor for `discovery_best.json` (`best.intra_op`, `inter_op`, `execution_mode`, `graph_opt`, `cpu_mem_arena`, `mem_pattern`, `allow_spinning`).
- Play/stop selected audio.
- Copy transcript to clipboard.
- Download transcript to a text file.
- Download model files from Hugging Face.
- Convert local/HF model source to Whisper ONNX export.

Playback behavior:
- Uses Java Sound first.
- Falls back to external players if Java output line is unavailable.
- Supported fallback commands include `ffplay`, `mpv`, `cvlc`, `paplay`, `aplay` (Linux), `afplay` (macOS), and PowerShell `SoundPlayer` (Windows).

Model tooling in GUI:
- `Download Model` uses `huggingface-cli` (or `python3 -m huggingface_hub.commands.huggingface_cli`).
- `Convert to ONNX` uses `optimum-cli export onnx` (or `python3 -m optimum.exporters.onnx`).
- If those are missing, GUI also tries `uvx` fallbacks for both commands.
- Install optional Python tooling when needed:
```bash
pip install "huggingface_hub[cli]" "optimum[onnxruntime]"
```

## Output Files
- Per-file CSV: `results/benchmarks/inference_per_file*.csv`
- Per-file JSON: `results/benchmarks/inference_per_file*.json`
- Summary JSON: `results/benchmarks/inference_summary*.json`
- Optional transcript txt files (when `--write_txt` is enabled)

## CLI Arguments (Java Entrypoint)
Use `--help`:
```bash
java -cp target/whisper-onnx-cli-0.1.0.jar:target/dependency/* WhisperInferWithoutPipeline --help
```

Core flags:
- `--audio_dir`
- `--model_id`
- `--onnx_dir`
- `--language`
- `--task`
- `--max_new_tokens`
- `--warmup`
- `--limit_files`
- `--discovery_best_json`
- `--out_csv`
- `--out_json`
- `--out_summary_json`
- `--write_txt`
- `--compare_with`
- `--force_match`
- `--debug_tokens`
- `--no_timestamps_token`
- `--gui`

## Development Notes
- This project currently uses the default package (`src/main/java` without `package` declarations).
- Refactoring emphasis is functional safety; benchmark/inference behavior should remain stable.
- Preferred local verification command after edits:
```bash
mvn -q -DskipTests package
```

## Manual Pages
- `docs/man/whisper-infer.1.md`
- `docs/man/run_java.sh.1.md`
- `docs/man/run_gui.sh.1.md`
