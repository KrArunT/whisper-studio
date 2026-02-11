# Whisper Studio GUI Help

## Quick Start
1. Set `Audio file/dir`, `ONNX dir`, and `Model dir`.
2. Optional: set `HF model id`, then click **Download Model**.
3. Optional: click **Convert to ONNX** to export ONNX files into `ONNX dir`.
4. Edit runtime config fields and use **Load Config** / **Save Config**.
5. Click **Run** to start transcription.
6. Watch the **Transcript** tab update as each file finishes.
7. Select a file in the list to view its transcript and metrics.
8. Use **Play** and **Stop** to preview the selected audio.
9. Use **Copy** to copy the transcript and **Download** to save it.
10. Use **Stop Run** to cancel an in-progress transcription.

## Required Inputs
- `ONNX dir` must contain `encoder_model.onnx`, `decoder_model.onnx`, and (optional) `decoder_with_past_model.onnx`.
- `Model dir` should contain `tokenizer.json` or `vocab.json` plus `tokenizer_config.json`.
- `Audio file/dir` can be a single `.wav`, `.flac`, or `.mp3` file or a folder containing them.

## Modes
- **Benchmark mode** writes CSV/JSON summaries for latency analysis.
- **Transcription-only** skips CSV/JSON writing for lower latency while still showing live transcripts.

## Outputs
The GUI writes results under the chosen `Output dir`:
- `inference_per_file.gui.csv`
- `inference_per_file.gui.json`
- `inference_summary.gui.json`

## Notes
- Live transcription updates after each file is processed.
- MP3/FLAC playback requires Java audio SPI plugins (already included in this project).
- Runtime config editor writes/reads `discovery_best.json` style files with a `best` object.
- Model download requires `huggingface_hub` CLI.
- ONNX conversion requires Optimum ONNX exporter (`optimum-cli` or `python -m optimum.exporters.onnx`).
- If not installed globally, GUI also tries `uvx` fallback commands.
