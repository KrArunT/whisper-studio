# run_gui.sh(1)

## NAME
`run_gui.sh` - Build and launch Whisper Studio GUI

## SYNOPSIS
```bash
./run_gui.sh
```

## DESCRIPTION
Compatibility wrapper for GUI launch. Delegates to `./run_java.sh --gui`.

## ENVIRONMENT
- `ONNX_DIR` (default: `whisper-base-with-past`)
- `MODEL_DIR` (default: same as `ONNX_DIR`)
- `AUDIO_DIR` (default: `audio`)
- `NO_TIMESTAMPS_TOKEN` (default: `1`)
- `DISCOVERY_BEST_JSON` (default: `discovery_best.json` when present)

## GUI FEATURES
- Benchmark mode or transcription-only mode
- Stop current run
- Live transcript list and detail view
- Runtime config editor for `discovery_best.json` compatible `best` settings
- Audio playback with Java Sound + external player fallback
- Copy and download transcript
- Download model snapshot from Hugging Face
- Convert model source to ONNX from GUI

## OPTIONAL TOOLING
- Model download uses `huggingface-cli` (or `python3 -m huggingface_hub.commands.huggingface_cli`)
- ONNX conversion uses `optimum-cli export onnx` (or `python3 -m optimum.exporters.onnx`)
- GUI also attempts `uvx` fallbacks when available

## EXAMPLE
```bash
ONNX_DIR=whisper-base-with-past MODEL_DIR=whisper-base-with-past ./run_gui.sh
```

Equivalent unified command:
```bash
./run_java.sh --gui
```
