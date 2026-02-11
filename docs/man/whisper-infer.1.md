# whisper-infer(1)

## NAME
`whisper-infer` - Whisper ONNX transcription and benchmark runner (Java entrypoint)

## SYNOPSIS
```bash
java -cp target/whisper-onnx-cli-0.1.0.jar:target/dependency/* \
  WhisperInferWithoutPipeline [OPTIONS]
```

## DESCRIPTION
Runs Whisper encoder/decoder ONNX models over local audio files and produces transcripts and optional benchmark metrics.

## OPTIONS
- `--audio_dir <path>`: Input audio directory (or single audio path in GUI workflows).
- `--model_id <path-or-id>`: Model directory or model id.
- `--onnx_dir <path>`: ONNX model directory.
- `--language <code>`: Language code, e.g. `en`.
- `--task <task>`: `transcribe` or `translate`.
- `--max_new_tokens <n>`: Decoder max tokens per segment.
- `--warmup <n>`: Number of warmup runs.
- `--limit_files <n>`: Process first N files only.
- `--discovery_best_json <path>`: Runtime config JSON.
- `--out_csv <path>`: Per-file CSV output.
- `--out_json <path>`: Per-file JSON output.
- `--out_summary_json <path>`: Benchmark summary JSON output.
- `--write_txt`: Write per-file transcript text files.
- `--compare_with <path>`: Compare output text with reference JSON.
- `--force_match`: Replace output text with reference when mismatched.
- `--debug_tokens`: Print token-level debugging details.
- `--no_timestamps_token`: Add no-timestamps prompt token.
- `--gui`: Launch Swing GUI instead of CLI batch mode.
- `-h`, `--help`: Show option help.

## EXAMPLES
Run default CLI benchmark flow:
```bash
./run_java.sh
```

Run Java class directly:
```bash
java -cp target/whisper-onnx-cli-0.1.0.jar:target/dependency/* \
  WhisperInferWithoutPipeline \
  --audio_dir audio \
  --onnx_dir whisper-base-with-past \
  --model_id whisper-base-with-past \
  --language en \
  --task transcribe \
  --max_new_tokens 128
```

## OUTPUT
- CSV per file (`file`, `duration_s`, `end_to_end_s`, `rtf`, `text`)
- JSON per file
- Summary JSON with latency/RTF statistics

