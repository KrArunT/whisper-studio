#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./run_java.sh [--cli|--gui] [extra Java args...]

Modes:
  --cli      Run batch CLI inference (default)
  --gui      Launch Whisper Studio GUI

Environment:
  ONNX_DIR, MODEL_DIR, AUDIO_DIR, NO_TIMESTAMPS_TOKEN, DISCOVERY_BEST_JSON
  CLI-only: OUT_CSV, OUT_JSON, OUT_SUMMARY, COMPARE_WITH, FORCE_MATCH
EOF
}

MODE="${APP_MODE:-cli}"
if [[ $# -gt 0 ]]; then
  case "$1" in
    --gui|gui)
      MODE="gui"
      shift
      ;;
    --cli|cli)
      MODE="cli"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
  esac
fi
EXTRA_ARGS=("$@")

if [[ "$MODE" != "cli" && "$MODE" != "gui" ]]; then
  echo "Unsupported mode: $MODE"
  usage
  exit 1
fi

ONNX_DIR="${ONNX_DIR:-whisper-base-with-past}"
mkdir $ONNX_DIR
MODEL_DIR="${MODEL_DIR:-$ONNX_DIR}"
AUDIO_DIR="${AUDIO_DIR:-audio}"
NO_TIMESTAMPS_TOKEN="${NO_TIMESTAMPS_TOKEN:-1}"
DISCOVERY_BEST_JSON="${DISCOVERY_BEST_JSON:-}"

OUT_CSV="${OUT_CSV:-results/benchmarks/inference_per_file.csv}"
OUT_JSON="${OUT_JSON:-results/benchmarks/inference_per_file.json}"
OUT_SUMMARY="${OUT_SUMMARY:-results/benchmarks/inference_summary.json}"
COMPARE_WITH="${COMPARE_WITH:-}"
FORCE_MATCH="${FORCE_MATCH:-0}"

if [[ -z "$DISCOVERY_BEST_JSON" && -f "discovery_best.json" ]]; then
  DISCOVERY_BEST_JSON="discovery_best.json"
fi

if [[ "$MODE" == "cli" && -z "$COMPARE_WITH" ]]; then
  if [[ -f "results_py/benchmarks/inference_per_file.json" ]]; then
    COMPARE_WITH="results_py/benchmarks/inference_per_file.json"
    OUT_CSV="results_py/benchmarks/inference_per_file.java.csv"
    OUT_JSON="results_py/benchmarks/inference_per_file.java.json"
    OUT_SUMMARY="results_py/benchmarks/inference_summary.java.json"
  elif [[ -f "results/benchmarks/inference_per_file.json" ]]; then
    COMPARE_WITH="results/benchmarks/inference_per_file.json"
    OUT_CSV="results/benchmarks/inference_per_file.java.csv"
    OUT_JSON="results/benchmarks/inference_per_file.java.json"
    OUT_SUMMARY="results/benchmarks/inference_summary.java.json"
  fi
fi

if [[ ! -d "$ONNX_DIR" ]]; then
  echo "ONNX_DIR not found: $ONNX_DIR"
  echo "Set ONNX_DIR to the folder containing encoder_model.onnx/decoder_model.onnx."
  exit 1
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "MODEL_DIR not found: $MODEL_DIR"
  echo "Set MODEL_DIR to the folder containing tokenizer.json/vocab.json/tokenizer_config.json."
  exit 1
fi

mvn -q -DskipTests package

cmd=(
  java -cp target/whisper-onnx-cli-0.1.0.jar:target/dependency/*
  WhisperInferWithoutPipeline
  --audio_dir "$AUDIO_DIR"
  --onnx_dir "$ONNX_DIR"
  --model_id "$MODEL_DIR"
)

if [[ "$MODE" == "gui" ]]; then
  cmd+=(--gui)
else
  cmd+=(
    --language en
    --task transcribe
    --max_new_tokens 128
    --out_csv "$OUT_CSV"
    --out_json "$OUT_JSON"
    --out_summary_json "$OUT_SUMMARY"
    --write_txt
  )
  if [[ -n "$COMPARE_WITH" ]]; then
    cmd+=(--compare_with "$COMPARE_WITH")
  fi
  if [[ "$FORCE_MATCH" == "1" ]]; then
    cmd+=(--force_match)
  fi
fi

if [[ "$NO_TIMESTAMPS_TOKEN" == "1" ]]; then
  cmd+=(--no_timestamps_token)
fi

if [[ -n "$DISCOVERY_BEST_JSON" ]]; then
  cmd+=(--discovery_best_json "$DISCOVERY_BEST_JSON")
fi

cmd+=("${EXTRA_ARGS[@]}")
"${cmd[@]}"
