# run_java.sh(1)

## NAME
`run_java.sh` - Unified launcher for Whisper Java CLI and GUI

## SYNOPSIS
```bash
./run_java.sh [--cli|--gui] [extra Java args...]
```

## DESCRIPTION
Compiles the project with Maven and executes `WhisperInferWithoutPipeline` in CLI mode (default) or GUI mode.

## ENVIRONMENT
- `ONNX_DIR` (default: `whisper-base-with-past`)
- `MODEL_DIR` (default: same as `ONNX_DIR`)
- `AUDIO_DIR` (default: `audio`)
- `APP_MODE` (`cli` or `gui`, default: `cli`)
- `OUT_CSV` (default: `results/benchmarks/inference_per_file.csv`)
- `OUT_JSON` (default: `results/benchmarks/inference_per_file.json`)
- `OUT_SUMMARY` (default: `results/benchmarks/inference_summary.json`)
- `NO_TIMESTAMPS_TOKEN` (default: `1`)
- `DISCOVERY_BEST_JSON` (default: `discovery_best.json` when present)
- `COMPARE_WITH` (optional reference JSON)
- `FORCE_MATCH` (`0` default, set `1` to force text to reference)

## NOTES
- If `COMPARE_WITH` is unset and Python reference results exist, script auto-selects reference paths.
- `MODEL_DIR` must include tokenizer files.
- `ONNX_DIR` must include encoder/decoder ONNX files.
- GUI mode is equivalent to `./run_gui.sh` wrapper behavior.

## EXAMPLES
```bash
ONNX_DIR=whisper-base-with-past MODEL_DIR=whisper-base-with-past ./run_java.sh
```

```bash
./run_java.sh --gui
```

```bash
COMPARE_WITH=results_py/benchmarks/inference_per_file.json FORCE_MATCH=1 ./run_java.sh
```
