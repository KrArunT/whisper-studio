# Plan: Python to Java Conversion (whisper_infer_without_pipeline.py)

1. Baseline parity
- Capture current CLI flags, defaults, and output file formats.
- Identify required model artifacts: `encoder_model.onnx`, `decoder_model.onnx`, `decoder_with_past_model.onnx`, and tokenizer/config files.
- Document required inputs and outputs (CSV/JSON/TXT) and timing metrics.

2. Java architecture and dependencies
- Define a Java CLI entry point mirroring the Python flags.
- Implement audio loading/resampling (16 kHz mono float32), feature extraction (log-mel), and timing utilities.
- Add ONNX Runtime Java sessions with configurable session options.
- Add minimal tokenizer + special token handling to decode output tokens.

3. Core inference pipeline
- Run encoder, then decoder in a greedy loop with `max_new_tokens`.
- Apply language/task prompt tokens derived from tokenizer config when available.
- Track preprocess/model/decode timings; compute RTFs.

4. Outputs and validation
- Write per-file CSV and JSON results and a summary JSON with percentiles.
- Optional per-file `.txt` transcript output next to CSV.
- Validate on sample audio and compare outputs/timings against Python.

5. Follow-up improvements
- Add support for decoder-with-past and long-form timestamp heuristics.
- Expand audio codec support (MP3/FLAC) if the runtime lacks SPI decoders.
- Add tests and golden-file comparisons.
