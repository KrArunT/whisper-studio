final class GuiHelp {
    private GuiHelp() {
    }

    static String text() {
        return String.join("\n",
                "Whisper Studio quick help",
                "",
                "1) Choose audio file/dir, ONNX dir, and model dir.",
                "2) Optional: set HF model id and click Download Model.",
                "3) Optional: click Convert to ONNX to export ONNX files into ONNX dir.",
                "4) Edit runtime config fields (intra/inter threads, execution mode, graph opt, arenas).",
                "5) Use Load Config / Save Config for discovery_best.json compatible files.",
                "6) Click Run to start transcription.",
                "7) Live transcription appears in the Transcript tab as each file finishes.",
                "8) Select a file to view its transcript and metrics.",
                "9) Use Play/Stop to preview the selected audio.",
                "10) Use Copy/Download to export the transcript.",
                "11) Use Stop Run to cancel an in-progress transcription run.",
                "12) Choose Benchmark mode for CSV/JSON output or Transcription-only for lower latency.",
                "",
                "Outputs are written under the Output dir.",
                "Download requires huggingface_hub CLI and conversion requires optimum ONNX exporter (or uvx fallback)."
        );
    }
}
