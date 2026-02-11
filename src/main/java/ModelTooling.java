import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;

final class ModelTooling {
    private ModelTooling() {
    }

    static void downloadModel(String modelId, Path targetDir, Consumer<String> logSink) throws Exception {
        if (modelId == null || modelId.isBlank()) {
            throw new IllegalArgumentException("Model id is required.");
        }
        if (targetDir == null) {
            throw new IllegalArgumentException("Target directory is required.");
        }
        Files.createDirectories(targetDir);
        List<List<String>> candidates = new ArrayList<>();
        candidates.add(Arrays.asList(
                "huggingface-cli",
                "download",
                modelId,
                "--local-dir",
                targetDir.toAbsolutePath().toString()
        ));
        candidates.add(Arrays.asList(
                "python3",
                "-m",
                "huggingface_hub.commands.huggingface_cli",
                "download",
                modelId,
                "--local-dir",
                targetDir.toAbsolutePath().toString()
        ));
        candidates.add(Arrays.asList(
                "uvx",
                "--from",
                "huggingface_hub",
                "huggingface-cli",
                "download",
                modelId,
                "--local-dir",
                targetDir.toAbsolutePath().toString()
        ));
        runFirstSuccessful(
                candidates,
                logSink,
                "No Hugging Face downloader found. Install `huggingface_hub[cli]`."
        );
    }

    static void convertToOnnx(String modelSource, Path outDir, Consumer<String> logSink) throws Exception {
        if (modelSource == null || modelSource.isBlank()) {
            throw new IllegalArgumentException("Model source is required.");
        }
        if (outDir == null) {
            throw new IllegalArgumentException("ONNX output directory is required.");
        }
        Files.createDirectories(outDir);
        String outPath = outDir.toAbsolutePath().toString();
        List<List<String>> candidates = new ArrayList<>();
        candidates.add(Arrays.asList(
                "optimum-cli",
                "export",
                "onnx",
                "--model",
                modelSource,
                "--task",
                "automatic-speech-recognition-with-past",
                outPath
        ));
        candidates.add(Arrays.asList(
                "python3",
                "-m",
                "optimum.exporters.onnx",
                "--model",
                modelSource,
                "--task",
                "automatic-speech-recognition-with-past",
                outPath
        ));
        candidates.add(Arrays.asList(
                "uvx",
                "--from",
                "optimum[onnxruntime]",
                "optimum-cli",
                "export",
                "onnx",
                "--model",
                modelSource,
                "--task",
                "automatic-speech-recognition-with-past",
                outPath
        ));
        runFirstSuccessful(
                candidates,
                logSink,
                "No ONNX exporter found. Install `optimum[onnxruntime]`."
        );

        Path encoder = outDir.resolve("encoder_model.onnx");
        Path decoder = outDir.resolve("decoder_model.onnx");
        if (!Files.exists(encoder) || !Files.exists(decoder)) {
            throw new IllegalStateException("Export completed but required ONNX files were not found in: " + outDir);
        }
    }

    private static void runFirstSuccessful(List<List<String>> candidates, Consumer<String> logSink, String failMessage)
            throws Exception {
        Exception last = null;
        for (List<String> cmd : candidates) {
            if (logSink != null) {
                logSink.accept("$ " + String.join(" ", cmd));
            }
            try {
                int code = runCommand(cmd, logSink);
                if (code == 0) {
                    return;
                }
                last = new IllegalStateException("Command failed with exit code " + code + ": " + String.join(" ", cmd));
            } catch (IOException e) {
                last = e;
                if (logSink != null) {
                    logSink.accept("Tool not available: " + e.getMessage());
                }
            }
        }
        if (last == null) {
            throw new IllegalStateException(failMessage);
        }
        throw new IllegalStateException(failMessage + " Last error: " + last.getMessage(), last);
    }

    private static int runCommand(List<String> command, Consumer<String> logSink) throws IOException, InterruptedException {
        ProcessBuilder builder = new ProcessBuilder(command);
        builder.redirectErrorStream(true);
        Process process = builder.start();
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (logSink != null) {
                    logSink.accept(line);
                }
            }
        }
        return process.waitFor();
    }
}
