import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OrtSession.Result;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.apache.commons.cli.CommandLine;
import org.apache.commons.cli.CommandLineParser;
import org.apache.commons.cli.DefaultParser;
import org.apache.commons.cli.HelpFormatter;
import org.apache.commons.cli.Option;
import org.apache.commons.cli.Options;
import org.apache.commons.cli.ParseException;

import javax.swing.BorderFactory;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JList;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JProgressBar;
import javax.swing.JScrollPane;
import javax.swing.JSplitPane;
import javax.swing.JTabbedPane;
import javax.swing.JTextArea;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;
import javax.swing.DefaultListModel;
import javax.swing.ListSelectionModel;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import javax.sound.sampled.DataLine;
import javax.sound.sampled.SourceDataLine;
import javax.sound.sampled.UnsupportedAudioFileException;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.GradientPaint;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.GraphicsEnvironment;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.Insets;
import java.awt.RenderingHints;
import java.awt.Toolkit;
import java.awt.datatransfer.StringSelection;
import java.io.BufferedInputStream;
import java.io.BufferedWriter;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;

public class WhisperInferWithoutPipeline {
    private static final ObjectMapper MAPPER = new ObjectMapper()
            .enable(JsonParser.Feature.ALLOW_COMMENTS)
            .enable(JsonParser.Feature.ALLOW_SINGLE_QUOTES);
    private static final int SAMPLE_RATE = 16000;
    private static final int CHUNK_SECONDS = 30;
    private static final int CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS;
    private static final double TIMESTAMP_PRECISION_S = 0.02;

    private interface LogSink {
        void log(String line);
    }

    private interface ResultSink {
        void onResult(ResultRow row);
    }

    private interface StopSignal {
        boolean shouldStop();
    }

    private static final LogSink STDOUT = System.out::println;

    private static void log(LogSink sink, String line) {
        if (sink != null) {
            sink.log(line);
        }
    }

    private static boolean shouldStop(StopSignal stopSignal) {
        return stopSignal != null && stopSignal.shouldStop();
    }

    public static void main(String[] args) throws Exception {
        Args parsed = Args.parse(args);
        if (parsed.gui) {
            launchGui(parsed);
            return;
        }
        runOnce(parsed, STDOUT, false, null, true, null);
    }

    private static void runOnce(Args parsed, LogSink sink, boolean logTranscripts, ResultSink resultSink,
                                boolean benchmarkMode, StopSignal stopSignal) throws Exception {
        ensureParentDir(parsed.outCsv);
        ensureParentDir(parsed.outJson);
        ensureParentDir(parsed.outSummaryJson);

        Config cfg = resolveConfig(parsed.discoveryBestJson);

        Path modelDir = resolveModelDir(parsed.modelId, parsed.onnxDir);
        if (modelDir == null) {
            throw new IllegalStateException("Model directory not found. Provide a local --model_id or --onnx_dir.");
        }

        Tokenizer tokenizer = Tokenizer.load(modelDir, cfg);

        Map<String, String> compareTexts = parsed.compareWith.isEmpty()
                ? Collections.emptyMap()
                : ResultsIO.loadCompareMap(MAPPER, Paths.get(parsed.compareWith));
        int mismatchCount = 0;

        try (OrtEnvironment env = OrtEnvironment.getEnvironment();
             OrtSession.SessionOptions options = cfg.toSessionOptions();
             WhisperOnnxModel model = WhisperOnnxModel.load(env, options, Paths.get(parsed.onnxDir))) {

            printRuntimeInfo(model, sink);

            List<Path> audioFiles = listAudioFiles(Paths.get(parsed.audioDir), parsed.limitFiles);
            if (audioFiles.isEmpty()) {
                throw new IllegalStateException("No audio files found in " + parsed.audioDir);
            }

            if (parsed.warmup > 0) {
                Path warmupFile = audioFiles.get(0);
                AudioData warmupAudio = AudioData.load16kMono(warmupFile);
                for (int i = 0; i < parsed.warmup; i++) {
                    generateLongformFull(model, tokenizer, warmupAudio, parsed, stopSignal);
                }
            }

            List<ResultRow> rows = benchmarkMode ? new ArrayList<>() : Collections.emptyList();
            List<Double> modelOnlyList = benchmarkMode ? new ArrayList<>() : Collections.emptyList();
            List<Double> endToEndList = benchmarkMode ? new ArrayList<>() : Collections.emptyList();
            List<Double> loadList = benchmarkMode ? new ArrayList<>() : Collections.emptyList();
            List<Double> preprocessList = benchmarkMode ? new ArrayList<>() : Collections.emptyList();
            List<Double> decodeList = benchmarkMode ? new ArrayList<>() : Collections.emptyList();
            List<Double> rtfModelList = benchmarkMode ? new ArrayList<>() : Collections.emptyList();
            List<Double> rtfEndToEndList = benchmarkMode ? new ArrayList<>() : Collections.emptyList();

            Path txtDir = Paths.get(parsed.outCsv).getParent();

            for (Path path : audioFiles) {
                if (shouldStop(stopSignal)) {
                    log(sink, "Stop requested. Ending transcription.");
                    break;
                }
                long tLoad0 = System.nanoTime();
                AudioData audio = AudioData.load16kMono(path);
                double loadS = nanosToSeconds(System.nanoTime() - tLoad0);

                TranscriptionResult result = generateLongformFull(model, tokenizer, audio, parsed, stopSignal);

                double endToEndS = loadS + result.timings.endToEndS;
                double rtfModel = result.timings.modelOnlyS / Math.max(audio.durationSeconds, 1e-9);
                double rtfEndToEnd = endToEndS / Math.max(audio.durationSeconds, 1e-9);

                String finalText = result.text;
                if (!compareTexts.isEmpty()) {
                    String ref = compareTexts.get(rowKey(path));
                    if (ref != null && !ref.equals(finalText)) {
                        mismatchCount++;
                        if (parsed.forceMatch) {
                            finalText = ref;
                        }
                    }
                }

                ResultRow row = new ResultRow(
                        path.getFileName().toString(),
                        round(audio.durationSeconds, 3),
                        round(endToEndS, 4),
                        round(rtfEndToEnd, 6),
                        finalText
                );
                if (benchmarkMode) {
                    rows.add(row);
                }
                if (resultSink != null) {
                    resultSink.onResult(row);
                }

                if (logTranscripts) {
                    log(sink, "Transcript [" + path.getFileName() + "]:");
                    log(sink, finalText);
                }

                if (benchmarkMode) {
                    loadList.add(loadS);
                    preprocessList.add(result.timings.preprocessS);
                    modelOnlyList.add(result.timings.modelOnlyS);
                    decodeList.add(result.timings.decodeS);
                    endToEndList.add(endToEndS);
                    rtfModelList.add(rtfModel);
                    rtfEndToEndList.add(rtfEndToEnd);
                }

                if (parsed.writeTxt) {
                    String base = stripExtension(path.getFileName().toString());
                    Path outTxt = txtDir.resolve(base + ".transcript.txt");
                    Files.writeString(outTxt, result.text.trim() + "\n", StandardCharsets.UTF_8);
                }
            }

            Summary summary = null;
            if (benchmarkMode) {
                ResultsIO.writeCsv(parsed.outCsv, rows);
                ResultsIO.writeJson(MAPPER, parsed.outJson, rows);
                summary = Summary.build(cfg, parsed, rows.size(), modelOnlyList, endToEndList,
                        loadList, preprocessList, decodeList, rtfModelList, rtfEndToEndList);
                ResultsIO.writeJson(MAPPER, parsed.outSummaryJson, summary);
            }

            log(sink, "DONE");
            log(sink, "Config used:\n" + MAPPER.writerWithDefaultPrettyPrinter().writeValueAsString(cfg.asMap()));
            if (benchmarkMode && summary != null) {
                log(sink, "Per-file CSV: " + parsed.outCsv);
                log(sink, "Per-file JSON: " + parsed.outJson);
                log(sink, "Summary JSON: " + parsed.outSummaryJson);
                log(sink, "Model-only p95(s): " + summary.latencyModelOnlyS.p95 +
                        " | End-to-end p95(s): " + summary.latencyEndToEndS.p95);
            }
            if (!compareTexts.isEmpty()) {
                log(sink, "Comparison mismatches: " + mismatchCount +
                        (parsed.forceMatch ? " (forced to match reference)" : ""));
            }
        }
    }

    private static void printRuntimeInfo(WhisperOnnxModel model, LogSink sink) {
        log(sink, "Runtime:");
        log(sink, "  decoder_with_past: " + (model.hasDecoderWithPast() ? "enabled" : "disabled"));
        log(sink, "  mp3_spis: " + detectMp3Spi());
        log(sink, "  flac_spis: " + detectFlacSpi());
        model.printDecoderWithPastInfo(sink);
    }

    private static void launchGui(Args defaults) {
        if (GraphicsEnvironment.isHeadless()) {
            throw new IllegalStateException("GUI mode requested but no display is available.");
        }
        SwingUtilities.invokeLater(() -> {
            JFrame frame = new JFrame("Whisper Studio");
            frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);

            Font titleFont = new Font("Times New Roman", Font.BOLD, 28);
            Font subtitleFont = new Font("Arial", Font.PLAIN, 13);
            Font uiFont = new Font("Arial", Font.PLAIN, 13);
            Font monoFont = new Font("Arial", Font.PLAIN, 12);

            JPanel root = new JPanel(new BorderLayout(12, 12));
            root.setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));

            JPanel header = new GradientPanel(new Color(18, 42, 58), new Color(24, 111, 119));
            header.setBorder(BorderFactory.createEmptyBorder(16, 16, 16, 16));
            header.setLayout(new BorderLayout());

            JLabel title = new JLabel("Whisper Studio");
            title.setFont(titleFont);
            title.setForeground(Color.WHITE);
            JLabel subtitle = new JLabel("ONNX transcription workspace");
            subtitle.setFont(subtitleFont);
            subtitle.setForeground(new Color(220, 242, 246));

            JPanel headerText = new JPanel(new BorderLayout());
            headerText.setOpaque(false);
            headerText.add(title, BorderLayout.NORTH);
            headerText.add(subtitle, BorderLayout.SOUTH);

            JLabel headerBadge = new JLabel("JAVA · ONNX");
            headerBadge.setFont(new Font("Arial", Font.BOLD, 11));
            headerBadge.setForeground(new Color(232, 248, 252));
            headerBadge.setBorder(BorderFactory.createCompoundBorder(
                    BorderFactory.createLineBorder(new Color(200, 235, 242), 1),
                    BorderFactory.createEmptyBorder(4, 8, 4, 8)
            ));

            header.add(headerText, BorderLayout.WEST);
            header.add(headerBadge, BorderLayout.EAST);

            JPanel form = new JPanel(new GridBagLayout());
            form.setBorder(BorderFactory.createTitledBorder(
                    BorderFactory.createLineBorder(new Color(210, 210, 210), 1),
                    "Configuration"
            ));
            GridBagConstraints gbc = new GridBagConstraints();
            gbc.insets = new Insets(4, 4, 4, 4);
            gbc.fill = GridBagConstraints.HORIZONTAL;

            DefaultListModel<String> fileListModel = new DefaultListModel<>();
            JList<String> fileList = new JList<>(fileListModel);
            fileList.setSelectionMode(ListSelectionModel.SINGLE_SELECTION);
            fileList.setFont(uiFont);

            JTextField audioField = new JTextField(defaults.audioDir, 32);
            audioField.setFont(uiFont);
            JButton audioBrowse = new JButton("Browse");
            audioBrowse.addActionListener(e -> {
                choosePath(frame, audioField, JFileChooser.FILES_AND_DIRECTORIES);
                updateAudioList(audioField.getText().trim(), fileListModel, fileList);
            });

            JTextField onnxField = new JTextField(defaults.onnxDir, 32);
            onnxField.setFont(uiFont);
            JButton onnxBrowse = new JButton("Browse");
            onnxBrowse.addActionListener(e -> choosePath(frame, onnxField, JFileChooser.DIRECTORIES_ONLY));

            JTextField modelField = new JTextField(defaults.modelId, 32);
            modelField.setFont(uiFont);
            JButton modelBrowse = new JButton("Browse");
            modelBrowse.addActionListener(e -> choosePath(frame, modelField, JFileChooser.DIRECTORIES_ONLY));

            JTextField outDirField = new JTextField("results/gui", 32);
            outDirField.setFont(uiFont);
            JButton outBrowse = new JButton("Browse");
            outBrowse.addActionListener(e -> choosePath(frame, outDirField, JFileChooser.DIRECTORIES_ONLY));

            JTextField configPathField = new JTextField(defaultDiscoveryConfigPath(defaults.discoveryBestJson), 32);
            configPathField.setFont(uiFont);
            JButton configBrowse = new JButton("Browse");
            configBrowse.addActionListener(e -> choosePath(frame, configPathField, JFileChooser.FILES_ONLY));

            JTextField intraOpField = new JTextField(6);
            intraOpField.setFont(uiFont);
            JTextField interOpField = new JTextField(6);
            interOpField.setFont(uiFont);
            JComboBox<String> executionModeBox = new JComboBox<>(new String[]{"SEQUENTIAL", "PARALLEL"});
            executionModeBox.setFont(uiFont);
            JComboBox<String> graphOptBox = new JComboBox<>(new String[]{"ENABLE_ALL", "ENABLE_EXTENDED"});
            graphOptBox.setFont(uiFont);
            JCheckBox cpuArenaBox = new JCheckBox("cpu_mem_arena");
            cpuArenaBox.setFont(uiFont);
            JCheckBox memPatternBox = new JCheckBox("mem_pattern");
            memPatternBox.setFont(uiFont);
            JCheckBox allowSpinningBox = new JCheckBox("allow_spinning");
            allowSpinningBox.setFont(uiFont);
            JButton loadConfigButton = new JButton("Load Config");
            loadConfigButton.setFont(uiFont);
            JButton saveConfigButton = new JButton("Save Config");
            saveConfigButton.setFont(uiFont);

            JTextField languageField = new JTextField(defaults.language, 16);
            languageField.setFont(uiFont);
            JTextField taskField = new JTextField(defaults.task, 16);
            taskField.setFont(uiFont);
            JTextField maxTokensField = new JTextField(String.valueOf(defaults.maxNewTokens), 8);
            maxTokensField.setFont(uiFont);
            JTextField hfModelField = new JTextField(defaultHubModelId(defaults.modelId), 32);
            hfModelField.setFont(uiFont);

            JButton downloadModelButton = new JButton("Download Model");
            downloadModelButton.setFont(uiFont);
            JButton convertOnnxButton = new JButton("Convert to ONNX");
            convertOnnxButton.setFont(uiFont);

            JCheckBox noTimestampsBox = new JCheckBox("Disable timestamps", defaults.noTimestampsToken);
            noTimestampsBox.setFont(uiFont);
            JCheckBox writeTxtBox = new JCheckBox("Write .txt transcripts", defaults.writeTxt);
            writeTxtBox.setFont(uiFont);
            JCheckBox benchmarkBox = new JCheckBox("Benchmark mode (CSV/JSON)", true);
            benchmarkBox.setFont(uiFont);
            JCheckBox transcribeBox = new JCheckBox("Transcription-only (lower latency)", false);
            transcribeBox.setFont(uiFont);

            int row = 0;
            addFormRow(form, gbc, row++, "Audio file/dir", audioField, audioBrowse);
            addFormRow(form, gbc, row++, "ONNX dir", onnxField, onnxBrowse);
            addFormRow(form, gbc, row++, "Model dir", modelField, modelBrowse);
            addFormRow(form, gbc, row++, "Output dir", outDirField, outBrowse);
            addFormRow(form, gbc, row++, "Config JSON", configPathField, configBrowse);
            addFormRow(form, gbc, row++, "Language", languageField, null);
            addFormRow(form, gbc, row++, "Task", taskField, null);
            addFormRow(form, gbc, row++, "Max new tokens", maxTokensField, null);
            addFormRow(form, gbc, row++, "HF model id", hfModelField, null);

            JPanel runtimePanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 0));
            runtimePanel.add(new JLabel("intra_op"));
            runtimePanel.add(intraOpField);
            runtimePanel.add(new JLabel("inter_op"));
            runtimePanel.add(interOpField);
            runtimePanel.add(new JLabel("execution_mode"));
            runtimePanel.add(executionModeBox);
            runtimePanel.add(new JLabel("graph_opt"));
            runtimePanel.add(graphOptBox);
            runtimePanel.add(cpuArenaBox);
            runtimePanel.add(memPatternBox);
            runtimePanel.add(allowSpinningBox);
            runtimePanel.add(loadConfigButton);
            runtimePanel.add(saveConfigButton);
            gbc.gridx = 0;
            gbc.gridy = row++;
            gbc.gridwidth = 3;
            gbc.weightx = 1.0;
            form.add(runtimePanel, gbc);
            gbc.gridwidth = 1;

            JPanel modelOpsPanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 0));
            modelOpsPanel.add(downloadModelButton);
            modelOpsPanel.add(convertOnnxButton);
            gbc.gridx = 0;
            gbc.gridy = row++;
            gbc.gridwidth = 3;
            gbc.weightx = 1.0;
            form.add(modelOpsPanel, gbc);
            gbc.gridwidth = 1;

            JPanel flagsPanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 0));
            flagsPanel.add(noTimestampsBox);
            flagsPanel.add(writeTxtBox);
            flagsPanel.add(benchmarkBox);
            flagsPanel.add(transcribeBox);
            gbc.gridx = 0;
            gbc.gridy = row;
            gbc.gridwidth = 3;
            gbc.weightx = 1.0;
            form.add(flagsPanel, gbc);
            gbc.gridwidth = 1;

            benchmarkBox.addItemListener(e -> {
                if (benchmarkBox.isSelected()) {
                    transcribeBox.setSelected(false);
                }
            });
            transcribeBox.addItemListener(e -> {
                if (transcribeBox.isSelected()) {
                    benchmarkBox.setSelected(false);
                }
            });

            updateAudioList(audioField.getText().trim(), fileListModel, fileList);

            JTextArea transcriptArea = new JTextArea(18, 40);
            transcriptArea.setEditable(false);
            transcriptArea.setLineWrap(true);
            transcriptArea.setWrapStyleWord(true);
            transcriptArea.setFont(new Font("Times New Roman", Font.PLAIN, 16));
            transcriptArea.setBackground(new Color(248, 246, 242));
            transcriptArea.setBorder(BorderFactory.createEmptyBorder(8, 8, 8, 8));

            JLabel selectedFileLabel = new JLabel("No transcript loaded");
            selectedFileLabel.setFont(new Font("Arial", Font.BOLD, 13));
            JLabel metricsLabel = new JLabel(" ");
            metricsLabel.setFont(uiFont);
            metricsLabel.setForeground(new Color(90, 90, 90));

            JButton playButton = new JButton("Play");
            playButton.setFont(uiFont);
            JButton stopAudioButton = new JButton("Stop");
            stopAudioButton.setFont(uiFont);
            JButton copyButton = new JButton("Copy");
            copyButton.setFont(uiFont);
            JButton downloadButton = new JButton("Download");
            downloadButton.setFont(uiFont);

            JPanel transcriptActions = new JPanel(new FlowLayout(FlowLayout.RIGHT, 6, 0));
            transcriptActions.add(playButton);
            transcriptActions.add(stopAudioButton);
            transcriptActions.add(copyButton);
            transcriptActions.add(downloadButton);

            JPanel transcriptHeader = new JPanel(new BorderLayout(8, 2));
            transcriptHeader.setBorder(BorderFactory.createEmptyBorder(4, 4, 4, 4));
            transcriptHeader.add(selectedFileLabel, BorderLayout.NORTH);
            transcriptHeader.add(metricsLabel, BorderLayout.SOUTH);
            transcriptHeader.add(transcriptActions, BorderLayout.EAST);

            JScrollPane transcriptScroll = new JScrollPane(transcriptArea);

            JPanel transcriptRight = new JPanel(new BorderLayout(6, 6));
            transcriptRight.add(transcriptHeader, BorderLayout.NORTH);
            transcriptRight.add(transcriptScroll, BorderLayout.CENTER);

            JScrollPane fileScroll = new JScrollPane(fileList);
            fileScroll.setPreferredSize(new Dimension(200, 400));
            JPanel filesPanel = new JPanel(new BorderLayout(6, 6));
            JLabel filesLabel = new JLabel("Files");
            filesLabel.setFont(new Font("Arial", Font.BOLD, 12));
            filesPanel.add(filesLabel, BorderLayout.NORTH);
            filesPanel.add(fileScroll, BorderLayout.CENTER);

            JSplitPane transcriptSplit = new JSplitPane(JSplitPane.HORIZONTAL_SPLIT, filesPanel, transcriptRight);
            transcriptSplit.setResizeWeight(0.25);

            JTextArea outputArea = new JTextArea(14, 60);
            outputArea.setEditable(false);
            outputArea.setFont(monoFont);
            outputArea.setBackground(new Color(18, 22, 28));
            outputArea.setForeground(new Color(220, 230, 236));
            outputArea.setBorder(BorderFactory.createEmptyBorder(8, 8, 8, 8));
            JScrollPane logScroll = new JScrollPane(outputArea);

            JTextArea summaryArea = new JTextArea(14, 60);
            summaryArea.setEditable(false);
            summaryArea.setFont(monoFont);
            summaryArea.setBackground(new Color(245, 245, 245));
            summaryArea.setBorder(BorderFactory.createEmptyBorder(8, 8, 8, 8));
            JScrollPane summaryScroll = new JScrollPane(summaryArea);

            JTabbedPane tabs = new JTabbedPane();
            tabs.addTab("Transcript", transcriptSplit);
            tabs.addTab("Logs", logScroll);
            tabs.addTab("Summary", summaryScroll);

            JLabel statusLabel = new JLabel("Idle");
            statusLabel.setFont(uiFont);
            statusLabel.setForeground(new Color(60, 60, 60));
            JProgressBar progressBar = new JProgressBar();
            progressBar.setIndeterminate(true);
            progressBar.setVisible(false);
            progressBar.setPreferredSize(new Dimension(160, 10));

            JButton runButton = new JButton("Run");
            runButton.setFont(new Font("Arial", Font.BOLD, 13));
            runButton.setBackground(new Color(24, 111, 119));
            runButton.setForeground(Color.WHITE);
            runButton.setOpaque(true);
            runButton.setBorder(BorderFactory.createEmptyBorder(6, 16, 6, 16));
            JButton stopRunButton = new JButton("Stop Run");
            stopRunButton.setFont(new Font("Arial", Font.BOLD, 13));
            stopRunButton.setBackground(new Color(175, 48, 48));
            stopRunButton.setForeground(Color.WHITE);
            stopRunButton.setOpaque(true);
            stopRunButton.setBorder(BorderFactory.createEmptyBorder(6, 16, 6, 16));
            stopRunButton.setEnabled(false);
            JButton helpButton = new JButton("Help");
            helpButton.setFont(uiFont);

            AtomicReference<Map<String, ResultRow>> transcriptRef = new AtomicReference<>(Collections.emptyMap());
            AtomicReference<AudioPlaybackController.Handle> audioRef = new AtomicReference<>(null);
            AtomicReference<SwingWorker<Void, String>> workerRef = new AtomicReference<>(null);
            AtomicReference<SwingWorker<Void, String>> modelTaskRef = new AtomicReference<>(null);
            AtomicReference<Boolean> stopRequested = new AtomicReference<>(false);

            try {
                Config cfg = loadConfigForEditor(configPathField.getText().trim());
                applyConfigToEditor(cfg, intraOpField, interOpField, executionModeBox, graphOptBox,
                        cpuArenaBox, memPatternBox, allowSpinningBox);
            } catch (Exception ex) {
                Config cfg = Config.suggested();
                applyConfigToEditor(cfg, intraOpField, interOpField, executionModeBox, graphOptBox,
                        cpuArenaBox, memPatternBox, allowSpinningBox);
                outputArea.append("WARN: Failed to load runtime config: " + ex.getMessage() + "\n");
            }

            loadConfigButton.addActionListener(e -> {
                try {
                    Config cfg = loadConfigForEditor(configPathField.getText().trim());
                    applyConfigToEditor(cfg, intraOpField, interOpField, executionModeBox, graphOptBox,
                            cpuArenaBox, memPatternBox, allowSpinningBox);
                    statusLabel.setText("Runtime config loaded");
                } catch (Exception ex) {
                    JOptionPane.showMessageDialog(frame, "Failed to load config: " + ex.getMessage(),
                            "Config error", JOptionPane.ERROR_MESSAGE);
                }
            });

            saveConfigButton.addActionListener(e -> {
                try {
                    Config cfg = configFromEditor(intraOpField, interOpField, executionModeBox, graphOptBox,
                            cpuArenaBox, memPatternBox, allowSpinningBox);
                    String pathText = normalizeConfigPath(configPathField.getText().trim());
                    configPathField.setText(pathText);
                    Path configPath = Paths.get(pathText);
                    writeDiscoveryBestJson(configPath, cfg);
                    statusLabel.setText("Runtime config saved");
                    outputArea.append("Saved runtime config: " + configPath + "\n");
                } catch (Exception ex) {
                    JOptionPane.showMessageDialog(frame, "Failed to save config: " + ex.getMessage(),
                            "Config error", JOptionPane.ERROR_MESSAGE);
                }
            });

            fileList.addListSelectionListener(e -> {
                if (e.getValueIsAdjusting()) {
                    return;
                }
                String file = fileList.getSelectedValue();
                Map<String, ResultRow> map = transcriptRef.get();
                ResultRow rowData = map.get(file);
                if (rowData == null) {
                    selectedFileLabel.setText("No transcript loaded");
                    metricsLabel.setText(" ");
                    transcriptArea.setText("");
                    return;
                }
                selectedFileLabel.setText(rowData.file);
                metricsLabel.setText(String.format(Locale.ROOT,
                        "Duration: %.2fs   End-to-end: %.2fs   RTF: %.4f",
                        rowData.durationS, rowData.endToEndS, rowData.rtf));
                transcriptArea.setText(rowData.text);
                transcriptArea.setCaretPosition(0);
            });

            playButton.addActionListener(e -> {
                Path audioPath = resolveSelectedAudioPath(audioField.getText().trim(), fileList.getSelectedValue());
                if (audioPath == null) {
                    JOptionPane.showMessageDialog(frame, "Select an audio file to play.", "No audio selected", JOptionPane.WARNING_MESSAGE);
                    return;
                }
                AudioPlaybackController.stop(audioRef);
                try {
                    AudioPlaybackController.Handle player = AudioPlaybackController.play(audioPath);
                    audioRef.set(player);
                } catch (Exception ex) {
                    JOptionPane.showMessageDialog(frame, "Failed to play audio: " + ex.getMessage(), "Playback error", JOptionPane.ERROR_MESSAGE);
                }
            });

            stopAudioButton.addActionListener(e -> AudioPlaybackController.stop(audioRef));

            copyButton.addActionListener(e -> {
                String text = transcriptArea.getText();
                if (text == null || text.isBlank()) {
                    JOptionPane.showMessageDialog(frame, "No transcript to copy.", "Copy", JOptionPane.WARNING_MESSAGE);
                    return;
                }
                Toolkit.getDefaultToolkit().getSystemClipboard().setContents(new StringSelection(text), null);
                statusLabel.setText("Transcript copied to clipboard");
            });

            downloadButton.addActionListener(e -> {
                String text = transcriptArea.getText();
                if (text == null || text.isBlank()) {
                    JOptionPane.showMessageDialog(frame, "No transcript to save.", "Download", JOptionPane.WARNING_MESSAGE);
                    return;
                }
                JFileChooser chooser = new JFileChooser();
                String baseName = fileList.getSelectedValue();
                if (baseName == null || baseName.isBlank()) {
                    Path audioPath = resolveSelectedAudioPath(audioField.getText().trim(), null);
                    if (audioPath != null) {
                        baseName = stripExtension(audioPath.getFileName().toString()) + ".transcript.txt";
                    } else {
                        baseName = "transcript.txt";
                    }
                } else {
                    baseName = stripExtension(baseName) + ".transcript.txt";
                }
                File outDir = new File(outDirField.getText().trim().isEmpty() ? "." : outDirField.getText().trim());
                chooser.setSelectedFile(new File(outDir, baseName));
                if (chooser.showSaveDialog(frame) == JFileChooser.APPROVE_OPTION) {
                    try {
                        Files.writeString(chooser.getSelectedFile().toPath(), text.trim() + "\n", StandardCharsets.UTF_8);
                        statusLabel.setText("Transcript saved");
                    } catch (IOException ex) {
                        JOptionPane.showMessageDialog(frame, "Failed to save transcript: " + ex.getMessage(), "Save error", JOptionPane.ERROR_MESSAGE);
                    }
                }
            });

            downloadModelButton.addActionListener(e -> {
                SwingWorker<Void, String> runWorker = workerRef.get();
                if (runWorker != null && !runWorker.isDone()) {
                    JOptionPane.showMessageDialog(frame, "Wait for the current run to finish or stop it first.", "Busy", JOptionPane.WARNING_MESSAGE);
                    return;
                }
                SwingWorker<Void, String> current = modelTaskRef.get();
                if (current != null && !current.isDone()) {
                    JOptionPane.showMessageDialog(frame, "A model task is already running.", "Busy", JOptionPane.WARNING_MESSAGE);
                    return;
                }

                String hfModelId = hfModelField.getText().trim();
                if (hfModelId.isEmpty()) {
                    JOptionPane.showMessageDialog(frame, "HF model id is required.", "Missing input", JOptionPane.ERROR_MESSAGE);
                    return;
                }
                String modelDirText = modelField.getText().trim();
                if (modelDirText.isEmpty()) {
                    modelDirText = Paths.get("models", sanitizeModelId(hfModelId)).toString();
                    modelField.setText(modelDirText);
                }
                final String finalModelDir = modelDirText;
                final boolean[] success = {true};

                outputArea.append("Starting model download...\n");
                statusLabel.setText("Downloading model...");
                progressBar.setVisible(true);
                downloadModelButton.setEnabled(false);
                convertOnnxButton.setEnabled(false);
                runButton.setEnabled(false);

                SwingWorker<Void, String> worker = new SwingWorker<>() {
                    @Override
                    protected Void doInBackground() {
                        try {
                            ModelTooling.downloadModel(hfModelId, Paths.get(finalModelDir), this::publish);
                            publish("Model download completed: " + finalModelDir);
                        } catch (Exception ex) {
                            success[0] = false;
                            publish("ERROR: " + ex.getMessage());
                        }
                        return null;
                    }

                    @Override
                    protected void process(List<String> chunks) {
                        for (String line : chunks) {
                            outputArea.append(line);
                            outputArea.append("\n");
                        }
                    }

                    @Override
                    protected void done() {
                        progressBar.setVisible(false);
                        statusLabel.setText(success[0] ? "Model download finished" : "Model download failed");
                        downloadModelButton.setEnabled(true);
                        convertOnnxButton.setEnabled(true);
                        runButton.setEnabled(true);
                    }
                };
                modelTaskRef.set(worker);
                worker.execute();
            });

            convertOnnxButton.addActionListener(e -> {
                SwingWorker<Void, String> runWorker = workerRef.get();
                if (runWorker != null && !runWorker.isDone()) {
                    JOptionPane.showMessageDialog(frame, "Wait for the current run to finish or stop it first.", "Busy", JOptionPane.WARNING_MESSAGE);
                    return;
                }
                SwingWorker<Void, String> current = modelTaskRef.get();
                if (current != null && !current.isDone()) {
                    JOptionPane.showMessageDialog(frame, "A model task is already running.", "Busy", JOptionPane.WARNING_MESSAGE);
                    return;
                }

                String onnxDirText = onnxField.getText().trim();
                String hfModelId = hfModelField.getText().trim();
                String modelDirText = modelField.getText().trim();
                if (onnxDirText.isEmpty()) {
                    String base = hfModelId.isEmpty() ? "whisper-model" : sanitizeModelId(hfModelId);
                    onnxDirText = Paths.get(base + "-onnx").toString();
                    onnxField.setText(onnxDirText);
                }

                String modelSource = "";
                if (!modelDirText.isEmpty() && Files.isDirectory(Paths.get(modelDirText))) {
                    modelSource = modelDirText;
                } else if (!hfModelId.isEmpty()) {
                    modelSource = hfModelId;
                }
                if (modelSource.isEmpty()) {
                    JOptionPane.showMessageDialog(frame, "Provide a local model dir or HF model id.", "Missing input", JOptionPane.ERROR_MESSAGE);
                    return;
                }

                final String finalOnnxDir = onnxDirText;
                final String finalModelSource = modelSource;
                final boolean[] success = {true};

                outputArea.append("Starting ONNX conversion...\n");
                statusLabel.setText("Converting to ONNX...");
                progressBar.setVisible(true);
                downloadModelButton.setEnabled(false);
                convertOnnxButton.setEnabled(false);
                runButton.setEnabled(false);

                SwingWorker<Void, String> worker = new SwingWorker<>() {
                    @Override
                    protected Void doInBackground() {
                        try {
                            ModelTooling.convertToOnnx(finalModelSource, Paths.get(finalOnnxDir), this::publish);
                            publish("ONNX conversion completed: " + finalOnnxDir);
                        } catch (Exception ex) {
                            success[0] = false;
                            publish("ERROR: " + ex.getMessage());
                        }
                        return null;
                    }

                    @Override
                    protected void process(List<String> chunks) {
                        for (String line : chunks) {
                            outputArea.append(line);
                            outputArea.append("\n");
                        }
                    }

                    @Override
                    protected void done() {
                        Path onnxOut = Paths.get(finalOnnxDir);
                        if (success[0] && (Files.exists(onnxOut.resolve("tokenizer.json")) || Files.exists(onnxOut.resolve("vocab.json")))) {
                            modelField.setText(finalOnnxDir);
                        }
                        progressBar.setVisible(false);
                        statusLabel.setText(success[0] ? "ONNX conversion finished" : "ONNX conversion failed");
                        downloadModelButton.setEnabled(true);
                        convertOnnxButton.setEnabled(true);
                        runButton.setEnabled(true);
                    }
                };
                modelTaskRef.set(worker);
                worker.execute();
            });

            helpButton.addActionListener(e -> JOptionPane.showMessageDialog(
                    frame,
                    GuiHelp.text(),
                    "Whisper Studio Help",
                    JOptionPane.INFORMATION_MESSAGE
            ));

            stopRunButton.addActionListener(e -> {
                stopRequested.set(true);
                SwingWorker<Void, String> worker = workerRef.get();
                if (worker != null) {
                    worker.cancel(true);
                }
                statusLabel.setText("Stopping...");
                stopRunButton.setEnabled(false);
            });

            runButton.addActionListener(e -> {
                stopRequested.set(false);
                String audioPath = audioField.getText().trim();
                String onnxDir = onnxField.getText().trim();
                String modelDir = modelField.getText().trim();
                String outDir = outDirField.getText().trim();
                String language = languageField.getText().trim();
                String task = taskField.getText().trim();
                String maxTokensText = maxTokensField.getText().trim();

                if (audioPath.isEmpty()) {
                    JOptionPane.showMessageDialog(frame, "Audio file/dir is required.", "Missing input", JOptionPane.ERROR_MESSAGE);
                    return;
                }
                if (onnxDir.isEmpty()) {
                    JOptionPane.showMessageDialog(frame, "ONNX dir is required.", "Missing input", JOptionPane.ERROR_MESSAGE);
                    return;
                }
                if (modelDir.isEmpty()) {
                    JOptionPane.showMessageDialog(frame, "Model dir is required.", "Missing input", JOptionPane.ERROR_MESSAGE);
                    return;
                }
                if (outDir.isEmpty()) {
                    outDir = "results/gui";
                    outDirField.setText(outDir);
                }
                if (!benchmarkBox.isSelected() && !transcribeBox.isSelected()) {
                    JOptionPane.showMessageDialog(frame, "Select Benchmark mode or Transcription-only mode.", "Missing mode", JOptionPane.WARNING_MESSAGE);
                    return;
                }
                updateAudioList(audioPath, fileListModel, fileList);

                int maxTokens;
                try {
                    maxTokens = Integer.parseInt(maxTokensText);
                } catch (NumberFormatException ex) {
                    JOptionPane.showMessageDialog(frame, "Max new tokens must be an integer.", "Invalid input", JOptionPane.ERROR_MESSAGE);
                    return;
                }

                Config editorConfig;
                try {
                    editorConfig = configFromEditor(intraOpField, interOpField, executionModeBox, graphOptBox,
                            cpuArenaBox, memPatternBox, allowSpinningBox);
                } catch (IllegalArgumentException ex) {
                    JOptionPane.showMessageDialog(frame, ex.getMessage(), "Invalid runtime config", JOptionPane.ERROR_MESSAGE);
                    return;
                }
                String configPathText = normalizeConfigPath(configPathField.getText().trim());
                configPathField.setText(configPathText);
                try {
                    writeDiscoveryBestJson(Paths.get(configPathText), editorConfig);
                } catch (IOException ex) {
                    JOptionPane.showMessageDialog(frame, "Failed to write runtime config: " + ex.getMessage(),
                            "Config error", JOptionPane.ERROR_MESSAGE);
                    return;
                }

                String outCsv = Paths.get(outDir, "inference_per_file.gui.csv").toString();
                String outJson = Paths.get(outDir, "inference_per_file.gui.json").toString();
                String outSummary = Paths.get(outDir, "inference_summary.gui.json").toString();

                Args runArgs = new Args(
                        audioPath,
                        modelDir,
                        onnxDir,
                        language.isEmpty() ? "en" : language,
                        task.isEmpty() ? "transcribe" : task,
                        maxTokens,
                        0,
                        0,
                        configPathText,
                        outCsv,
                        outJson,
                        outSummary,
                        writeTxtBox.isSelected(),
                        "",
                        false,
                        false,
                        noTimestampsBox.isSelected(),
                        false
                );

                AudioPlaybackController.stop(audioRef);
                outputArea.setText("");
                summaryArea.setText("");
                transcriptArea.setText("");
                selectedFileLabel.setText("Loading...");
                metricsLabel.setText(" ");
                fileListModel.clear();
                statusLabel.setText("Running...");
                progressBar.setVisible(true);
                runButton.setEnabled(false);
                stopRunButton.setEnabled(true);

                Map<String, ResultRow> liveMap = new LinkedHashMap<>();
                transcriptRef.set(liveMap);
                StopSignal stopSignal = () -> stopRequested.get() || Thread.currentThread().isInterrupted();
                ResultSink resultSink = rowData -> SwingUtilities.invokeLater(() -> {
                    liveMap.put(rowData.file, rowData);
                    if (fileListModel.indexOf(rowData.file) < 0) {
                        fileListModel.addElement(rowData.file);
                    }
                    fileList.setSelectedValue(rowData.file, true);
                    selectedFileLabel.setText(rowData.file);
                    metricsLabel.setText(String.format(Locale.ROOT,
                            "Duration: %.2fs   End-to-end: %.2fs   RTF: %.4f",
                            rowData.durationS, rowData.endToEndS, rowData.rtf));
                    transcriptArea.setText(rowData.text);
                    transcriptArea.setCaretPosition(0);
                    statusLabel.setText("Processed " + liveMap.size() + " file(s)");
                });

                SwingWorker<Void, String> worker = new SwingWorker<>() {
                    @Override
                    protected Void doInBackground() {
                        try {
                            boolean benchmarkMode = benchmarkBox.isSelected();
                            runOnce(runArgs, line -> publish(line), false, resultSink, benchmarkMode, stopSignal);
                        } catch (Exception ex) {
                            publish("ERROR: " + ex.getMessage());
                        }
                        return null;
                    }

                    @Override
                    protected void process(List<String> chunks) {
                        for (String line : chunks) {
                            outputArea.append(line);
                            outputArea.append("\n");
                        }
                    }

                    @Override
                    protected void done() {
                        try {
                            if (benchmarkBox.isSelected()) {
                                Map<String, ResultRow> rows = ResultsIO.loadResultRows(MAPPER, Paths.get(runArgs.outJson));
                                transcriptRef.set(rows);
                                fileListModel.clear();
                                for (String key : rows.keySet()) {
                                    fileListModel.addElement(key);
                                }
                                if (!rows.isEmpty()) {
                                    fileList.setSelectedIndex(0);
                                } else {
                                    selectedFileLabel.setText("No transcript loaded");
                                }
                            }
                        } catch (Exception ex) {
                            outputArea.append("ERROR: " + ex.getMessage() + "\n");
                        }

                        try {
                            Path summaryPath = Paths.get(runArgs.outSummaryJson);
                            if (benchmarkBox.isSelected() && Files.exists(summaryPath)) {
                                JsonNode summaryNode = MAPPER.readTree(summaryPath.toFile());
                                summaryArea.setText(MAPPER.writerWithDefaultPrettyPrinter().writeValueAsString(summaryNode));
                                summaryArea.setCaretPosition(0);
                            }
                        } catch (Exception ex) {
                            outputArea.append("ERROR: " + ex.getMessage() + "\n");
                        }

                        statusLabel.setText(stopRequested.get() ? "Stopped" : "Done");
                        progressBar.setVisible(false);
                        runButton.setEnabled(true);
                        stopRunButton.setEnabled(false);
                    }
                };
                workerRef.set(worker);
                worker.execute();
            });

            JPanel controls = new JPanel(new BorderLayout(8, 8));
            JPanel runControls = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 0));
            runControls.add(runButton);
            runControls.add(stopRunButton);
            controls.add(runControls, BorderLayout.WEST);
            JPanel statusPanel = new JPanel(new BorderLayout(6, 0));
            statusPanel.add(statusLabel, BorderLayout.WEST);
            statusPanel.add(progressBar, BorderLayout.CENTER);
            controls.add(statusPanel, BorderLayout.CENTER);
            controls.add(helpButton, BorderLayout.EAST);

            JScrollPane formScroll = new JScrollPane(form);
            formScroll.setBorder(BorderFactory.createEmptyBorder());

            JPanel leftPanel = new JPanel(new BorderLayout(8, 8));
            leftPanel.add(formScroll, BorderLayout.CENTER);
            leftPanel.add(controls, BorderLayout.SOUTH);

            JPanel rightPanel = new JPanel(new BorderLayout(8, 8));
            rightPanel.add(tabs, BorderLayout.CENTER);

            JSplitPane mainSplit = new JSplitPane(JSplitPane.HORIZONTAL_SPLIT, leftPanel, rightPanel);
            mainSplit.setResizeWeight(0.35);
            mainSplit.setDividerLocation(360);

            root.add(header, BorderLayout.NORTH);
            root.add(mainSplit, BorderLayout.CENTER);

            frame.setContentPane(root);
            frame.setPreferredSize(new Dimension(1080, 720));
            frame.pack();
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
        });
    }

    private static void addFormRow(JPanel panel, GridBagConstraints gbc, int row, String label, JTextField field, JButton browse) {
        gbc.gridx = 0;
        gbc.gridy = row;
        gbc.weightx = 0.0;
        JLabel lbl = new JLabel(label);
        lbl.setFont(new Font("Arial", Font.BOLD, 12));
        panel.add(lbl, gbc);

        gbc.gridx = 1;
        gbc.weightx = 1.0;
        panel.add(field, gbc);

        gbc.gridx = 2;
        gbc.weightx = 0.0;
        if (browse != null) {
            panel.add(browse, gbc);
        } else {
            panel.add(new JLabel(""), gbc);
        }
    }

    private static void choosePath(JFrame frame, JTextField field, int selectionMode) {
        JFileChooser chooser = new JFileChooser();
        chooser.setFileSelectionMode(selectionMode);
        String current = field.getText().trim();
        if (!current.isEmpty()) {
            File currentFile = new File(current);
            if (currentFile.exists()) {
                chooser.setCurrentDirectory(currentFile.isDirectory() ? currentFile : currentFile.getParentFile());
            }
        }
        if (chooser.showOpenDialog(frame) == JFileChooser.APPROVE_OPTION) {
            field.setText(chooser.getSelectedFile().getAbsolutePath());
        }
    }

    private static void updateAudioList(String audioPath, DefaultListModel<String> model, JList<String> list) {
        model.clear();
        if (audioPath == null || audioPath.isEmpty()) {
            return;
        }
        try {
            Path path = Paths.get(audioPath);
            List<Path> files = listAudioFiles(path, 0);
            for (Path file : files) {
                model.addElement(file.getFileName().toString());
            }
            if (!model.isEmpty()) {
                list.setSelectedIndex(0);
            }
        } catch (Exception ignored) {
            // ignore invalid paths
        }
    }

    private static Path resolveSelectedAudioPath(String audioPath, String selectedFile) {
        if (audioPath == null || audioPath.isEmpty()) {
            return null;
        }
        Path base = Paths.get(audioPath);
        if (Files.isDirectory(base)) {
            if (selectedFile == null || selectedFile.isEmpty()) {
                return null;
            }
            return base.resolve(selectedFile);
        }
        return base;
    }

    private static String detectMp3Spi() {
        return detectSpi("javazoom.spi.mpeg.sampled.file.MpegAudioFileReader");
    }

    private static String detectFlacSpi() {
        return detectSpi("org.jflac.sound.spi.FlacAudioFileReader");
    }

    private static String detectSpi(String className) {
        try {
            Class.forName(className);
            return "available";
        } catch (ClassNotFoundException e) {
            return "missing";
        }
    }

    private static TranscriptionResult generateLongformFull(
            WhisperOnnxModel model,
            Tokenizer tokenizer,
            AudioData audio,
            Args args,
            StopSignal stopSignal
    ) throws OrtException {
        if (shouldStop(stopSignal)) {
            return new TranscriptionResult("", new Timings(0.0, 0.0, 0.0));
        }
        if (audio.samples.length <= CHUNK_SAMPLES) {
            SegmentResult segment = generateSegment(model, tokenizer, audio.samples, args);
            return new TranscriptionResult(segment.text, segment.timings);
        }
        return generateSegmentedLongform(model, tokenizer, audio, args, stopSignal);
    }

    private static TranscriptionResult generateSegmentedLongform(
            WhisperOnnxModel model,
            Tokenizer tokenizer,
            AudioData audio,
            Args args,
            StopSignal stopSignal
    ) throws OrtException {
        StringBuilder fullText = new StringBuilder();
        double preprocessS = 0.0;
        double modelOnlyS = 0.0;
        double decodeS = 0.0;

        int offset = 0;
        int maxSegments = Math.max(1, (audio.samples.length / CHUNK_SAMPLES) + 2);
        int segments = 0;

        while (offset < audio.samples.length && segments < maxSegments) {
            if (shouldStop(stopSignal)) {
                break;
            }
            SegmentInput segmentInput = sliceAudio(audio.samples, offset, CHUNK_SAMPLES);
            SegmentResult segment = generateSegment(model, tokenizer, segmentInput.samples, args);

            if (!segment.text.isBlank()) {
                if (fullText.length() > 0 && !Character.isWhitespace(fullText.charAt(fullText.length() - 1))) {
                    fullText.append(' ');
                }
                fullText.append(segment.text.trim());
            }

            preprocessS += segment.timings.preprocessS;
            modelOnlyS += segment.timings.modelOnlyS;
            decodeS += segment.timings.decodeS;

            double advanceSeconds = segment.maxTimestampSeconds;
            if (advanceSeconds <= 0.1 || advanceSeconds > CHUNK_SECONDS) {
                advanceSeconds = segmentInput.actualDurationSeconds;
            }
            if (advanceSeconds <= 0.1) {
                advanceSeconds = CHUNK_SECONDS;
            }

            offset += (int) Math.round(advanceSeconds * SAMPLE_RATE);
            segments++;
        }

        return new TranscriptionResult(fullText.toString(), new Timings(preprocessS, modelOnlyS, decodeS));
    }

    private static SegmentResult generateSegment(
            WhisperOnnxModel model,
            Tokenizer tokenizer,
            float[] samples,
            Args args
    ) throws OrtException {
        long tPre0 = System.nanoTime();
        float[] paddedSamples = padOrTrim(samples, CHUNK_SAMPLES);
        float[][] features = WhisperFeatureExtractor.logMelSpectrogram(paddedSamples, SAMPLE_RATE);
        double preprocessS = nanosToSeconds(System.nanoTime() - tPre0);

        long tModel0 = System.nanoTime();
        int[] tokens = model.generateGreedy(features, tokenizer, args.language, args.task, args.maxNewTokens, args.noTimestampsToken);
        double modelOnlyS = nanosToSeconds(System.nanoTime() - tModel0);

        long tDecode0 = System.nanoTime();
        if (args.debugTokens) {
            float min = Float.POSITIVE_INFINITY;
            float max = Float.NEGATIVE_INFINITY;
            double sum = 0.0;
            int count = 0;
            for (float[] row : features) {
                for (float v : row) {
                    min = Math.min(min, v);
                    max = Math.max(max, v);
                    sum += v;
                    count++;
                }
            }
            double mean = count > 0 ? sum / count : 0.0;
            System.err.println("Feature stats: min=" + min + " max=" + max + " mean=" + mean);
            int textTokens = 0;
            int timestampTokens = 0;
            int specialTokens = 0;
            for (int id : tokens) {
                if (tokenizer.isTimestampToken(id)) {
                    timestampTokens++;
                } else if (tokenizer.specialTokenIds.contains(id)) {
                    specialTokens++;
                } else {
                    textTokens++;
                }
            }
            System.err.println("Token debug: total=" + tokens.length +
                    " text=" + textTokens +
                    " special=" + specialTokens +
                    " timestamp=" + timestampTokens);
            int preview = Math.min(tokens.length, 24);
            System.err.print("Token ids: ");
            for (int i = 0; i < preview; i++) {
                System.err.print(tokens[i]);
                if (i < preview - 1) {
                    System.err.print(",");
                }
            }
            System.err.println();
        }
        String text = tokenizer.decode(tokens, true);
        double decodeS = nanosToSeconds(System.nanoTime() - tDecode0);

        double maxTimestampSeconds = tokenizer.maxTimestampSeconds(tokens);
        return new SegmentResult(text, new Timings(preprocessS, modelOnlyS, decodeS), maxTimestampSeconds);
    }

    private static SegmentInput sliceAudio(float[] samples, int offset, int chunkSamples) {
        int end = Math.min(offset + chunkSamples, samples.length);
        int actualLen = Math.max(0, end - offset);
        float[] slice = new float[chunkSamples];
        if (actualLen > 0) {
            System.arraycopy(samples, offset, slice, 0, actualLen);
        }
        double actualDuration = actualLen / (double) SAMPLE_RATE;
        return new SegmentInput(slice, actualDuration);
    }

    private static float[] padOrTrim(float[] samples, int targetLength) {
        if (samples.length == targetLength) {
            return samples;
        }
        float[] out = new float[targetLength];
        int copyLen = Math.min(samples.length, targetLength);
        System.arraycopy(samples, 0, out, 0, copyLen);
        return out;
    }

    private static List<Path> listAudioFiles(Path path, int limit) throws IOException {
        if (!Files.exists(path)) {
            return Collections.emptyList();
        }
        List<Path> files = new ArrayList<>();
        if (!Files.isDirectory(path)) {
            String lower = path.getFileName().toString().toLowerCase(Locale.ROOT);
            if (lower.endsWith(".wav") || lower.endsWith(".flac") || lower.endsWith(".mp3")) {
                files.add(path);
            }
            return files;
        }
        Files.list(path)
                .filter(p -> {
                    String lower = p.getFileName().toString().toLowerCase(Locale.ROOT);
                    return lower.endsWith(".wav") || lower.endsWith(".flac") || lower.endsWith(".mp3");
                })
                .sorted()
                .forEach(files::add);
        if (limit > 0 && files.size() > limit) {
            return files.subList(0, limit);
        }
        return files;
    }

    private static void ensureParentDir(String path) throws IOException {
        Path parent = Paths.get(path).getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
    }

    private static double nanosToSeconds(long nanos) {
        return nanos / 1_000_000_000.0;
    }

    private static double round(double value, int decimals) {
        double scale = Math.pow(10, decimals);
        return Math.round(value * scale) / scale;
    }

    private static String stripExtension(String filename) {
        int idx = filename.lastIndexOf('.');
        return idx >= 0 ? filename.substring(0, idx) : filename;
    }

    private static String defaultHubModelId(String value) {
        if (value == null || value.isBlank()) {
            return "openai/whisper-base";
        }
        Path path = Paths.get(value);
        if (Files.exists(path)) {
            return "openai/whisper-base";
        }
        if (value.contains("/") && !value.contains(":") && !value.startsWith(".") && !value.startsWith("~")) {
            return value;
        }
        return "openai/whisper-base";
    }

    private static String sanitizeModelId(String modelId) {
        if (modelId == null || modelId.isBlank()) {
            return "whisper-model";
        }
        String out = modelId.trim().replace('\\', '-').replace('/', '-');
        out = out.replaceAll("[^a-zA-Z0-9._-]", "-");
        while (out.contains("--")) {
            out = out.replace("--", "-");
        }
        return out;
    }

    private static String defaultDiscoveryConfigPath(String discoveryBestJson) {
        if (discoveryBestJson != null && !discoveryBestJson.isBlank()) {
            return discoveryBestJson;
        }
        return "discovery_best.json";
    }

    private static String normalizeConfigPath(String pathText) {
        if (pathText == null || pathText.isBlank()) {
            return "discovery_best.json";
        }
        return pathText.trim();
    }

    private static Config loadConfigForEditor(String pathText) throws IOException {
        String normalized = normalizeConfigPath(pathText);
        Path path = Paths.get(normalized);
        if (!Files.exists(path)) {
            return Config.suggested();
        }
        return Config.fromDiscoveryJson(path);
    }

    private static void writeDiscoveryBestJson(Path path, Config cfg) throws IOException {
        ensureParentDir(path.toString());
        Map<String, Object> root = new LinkedHashMap<>();
        root.put("best", cfg.asMap());
        MAPPER.writerWithDefaultPrettyPrinter().writeValue(path.toFile(), root);
    }

    private static Config configFromEditor(
            JTextField intraOpField,
            JTextField interOpField,
            JComboBox<String> executionModeBox,
            JComboBox<String> graphOptBox,
            JCheckBox cpuArenaBox,
            JCheckBox memPatternBox,
            JCheckBox allowSpinningBox
    ) {
        int intraOp = parsePositiveInt(intraOpField.getText().trim(), "intra_op");
        int interOp = parsePositiveInt(interOpField.getText().trim(), "inter_op");
        String executionMode = selectedValue(executionModeBox, "SEQUENTIAL");
        String graphOpt = selectedValue(graphOptBox, "ENABLE_ALL");
        return new Config(
                intraOp,
                interOp,
                executionMode,
                graphOpt,
                cpuArenaBox.isSelected(),
                memPatternBox.isSelected(),
                allowSpinningBox.isSelected()
        );
    }

    private static void applyConfigToEditor(
            Config cfg,
            JTextField intraOpField,
            JTextField interOpField,
            JComboBox<String> executionModeBox,
            JComboBox<String> graphOptBox,
            JCheckBox cpuArenaBox,
            JCheckBox memPatternBox,
            JCheckBox allowSpinningBox
    ) {
        intraOpField.setText(String.valueOf(cfg.intraOp));
        interOpField.setText(String.valueOf(cfg.interOp));
        executionModeBox.setSelectedItem(cfg.executionMode == null ? "SEQUENTIAL" : cfg.executionMode.toUpperCase(Locale.ROOT));
        graphOptBox.setSelectedItem(cfg.graphOpt == null ? "ENABLE_ALL" : cfg.graphOpt.toUpperCase(Locale.ROOT));
        cpuArenaBox.setSelected(cfg.cpuMemArena);
        memPatternBox.setSelected(cfg.memPattern);
        allowSpinningBox.setSelected(cfg.allowSpinning);
    }

    private static int parsePositiveInt(String text, String fieldName) {
        int value;
        try {
            value = Integer.parseInt(text);
        } catch (NumberFormatException ex) {
            throw new IllegalArgumentException(fieldName + " must be an integer.");
        }
        if (value <= 0) {
            throw new IllegalArgumentException(fieldName + " must be > 0.");
        }
        return value;
    }

    private static String selectedValue(JComboBox<String> box, String fallback) {
        Object value = box.getSelectedItem();
        if (value == null) {
            return fallback;
        }
        String text = value.toString().trim();
        return text.isEmpty() ? fallback : text;
    }

    private static String rowKey(Path path) {
        return path.getFileName().toString();
    }

    private static Path resolveModelDir(String modelId, String onnxDir) {
        Path modelPath = Paths.get(modelId);
        if (Files.exists(modelPath)) {
            return modelPath;
        }
        Path onnxPath = Paths.get(onnxDir);
        if (Files.exists(onnxPath)) {
            return onnxPath;
        }
        return null;
    }

    private static Config resolveConfig(String discoveryBestJson) throws IOException {
        if (discoveryBestJson != null && !discoveryBestJson.isEmpty()) {
            return Config.fromDiscoveryJson(Paths.get(discoveryBestJson));
        }
        Path defaultPath = Paths.get("discovery_best.json");
        if (Files.exists(defaultPath)) {
            return Config.fromDiscoveryJson(defaultPath);
        }
        return Config.suggested();
    }

    private static class Args {
        final String audioDir;
        final String modelId;
        final String onnxDir;
        final String language;
        final String task;
        final int maxNewTokens;
        final int warmup;
        final int limitFiles;
        final String discoveryBestJson;
        final String outCsv;
        final String outJson;
        final String outSummaryJson;
        final boolean writeTxt;
        final String compareWith;
        final boolean forceMatch;
        final boolean debugTokens;
        final boolean noTimestampsToken;
        final boolean gui;

        private Args(String audioDir, String modelId, String onnxDir, String language, String task,
                     int maxNewTokens, int warmup, int limitFiles, String discoveryBestJson,
                     String outCsv, String outJson, String outSummaryJson, boolean writeTxt,
                     String compareWith, boolean forceMatch, boolean debugTokens,
                     boolean noTimestampsToken, boolean gui) {
            this.audioDir = audioDir;
            this.modelId = modelId;
            this.onnxDir = onnxDir;
            this.language = language;
            this.task = task;
            this.maxNewTokens = maxNewTokens;
            this.warmup = warmup;
            this.limitFiles = limitFiles;
            this.discoveryBestJson = discoveryBestJson;
            this.outCsv = outCsv;
            this.outJson = outJson;
            this.outSummaryJson = outSummaryJson;
            this.writeTxt = writeTxt;
            this.compareWith = compareWith;
            this.forceMatch = forceMatch;
            this.debugTokens = debugTokens;
            this.noTimestampsToken = noTimestampsToken;
            this.gui = gui;
        }

        static Args parse(String[] args) throws ParseException {
            Options options = new Options();
            options.addOption(Option.builder().longOpt("audio_dir").hasArg().build());
            options.addOption(Option.builder().longOpt("model_id").hasArg().build());
            options.addOption(Option.builder().longOpt("onnx_dir").hasArg().build());
            options.addOption(Option.builder().longOpt("language").hasArg().build());
            options.addOption(Option.builder().longOpt("task").hasArg().build());
            options.addOption(Option.builder().longOpt("max_new_tokens").hasArg().build());
            options.addOption(Option.builder().longOpt("warmup").hasArg().build());
            options.addOption(Option.builder().longOpt("limit_files").hasArg().build());
            options.addOption(Option.builder().longOpt("discovery_best_json").hasArg().build());
            options.addOption(Option.builder().longOpt("out_csv").hasArg().build());
            options.addOption(Option.builder().longOpt("out_json").hasArg().build());
            options.addOption(Option.builder().longOpt("out_summary_json").hasArg().build());
            options.addOption(Option.builder().longOpt("write_txt").build());
            options.addOption(Option.builder().longOpt("compare_with").hasArg().build());
            options.addOption(Option.builder().longOpt("force_match").build());
            options.addOption(Option.builder().longOpt("debug_tokens").build());
            options.addOption(Option.builder().longOpt("no_timestamps_token").build());
            options.addOption(Option.builder().longOpt("gui").build());
            options.addOption(Option.builder("h").longOpt("help").build());

            CommandLineParser parser = new DefaultParser();
            CommandLine cmd = parser.parse(options, args, false);

            if (cmd.hasOption("help")) {
                HelpFormatter formatter = new HelpFormatter();
                formatter.printHelp("WhisperInferWithoutPipeline", options);
                System.exit(0);
            }

            return new Args(
                    cmd.getOptionValue("audio_dir", "audio"),
                    cmd.getOptionValue("model_id", "openai/whisper-base"),
                    cmd.getOptionValue("onnx_dir", "whisper-base-with-past"),
                    cmd.getOptionValue("language", "en"),
                    cmd.getOptionValue("task", "transcribe"),
                    Integer.parseInt(cmd.getOptionValue("max_new_tokens", "128")),
                    Integer.parseInt(cmd.getOptionValue("warmup", "0")),
                    Integer.parseInt(cmd.getOptionValue("limit_files", "0")),
                    cmd.getOptionValue("discovery_best_json", ""),
                    cmd.getOptionValue("out_csv", "results/benchmarks/inference_per_file.csv"),
                    cmd.getOptionValue("out_json", "results/benchmarks/inference_per_file.json"),
                    cmd.getOptionValue("out_summary_json", "results/benchmarks/inference_summary.json"),
                    cmd.hasOption("write_txt"),
                    cmd.getOptionValue("compare_with", ""),
                    cmd.hasOption("force_match"),
                    cmd.hasOption("debug_tokens"),
                    cmd.hasOption("no_timestamps_token"),
                    cmd.hasOption("gui")
            );
        }
    }

    private static class Config {
        final int intraOp;
        final int interOp;
        final String executionMode;
        final String graphOpt;
        final boolean cpuMemArena;
        final boolean memPattern;
        final boolean allowSpinning;

        private Config(int intraOp, int interOp, String executionMode, String graphOpt,
                       boolean cpuMemArena, boolean memPattern, boolean allowSpinning) {
            this.intraOp = intraOp;
            this.interOp = interOp;
            this.executionMode = executionMode;
            this.graphOpt = graphOpt;
            this.cpuMemArena = cpuMemArena;
            this.memPattern = memPattern;
            this.allowSpinning = allowSpinning;
        }

        Map<String, Object> asMap() {
            Map<String, Object> cfgMap = new LinkedHashMap<>();
            cfgMap.put("intra_op", intraOp);
            cfgMap.put("inter_op", interOp);
            cfgMap.put("execution_mode", executionMode);
            cfgMap.put("graph_opt", graphOpt);
            cfgMap.put("cpu_mem_arena", cpuMemArena);
            cfgMap.put("mem_pattern", memPattern);
            cfgMap.put("allow_spinning", allowSpinning);
            return cfgMap;
        }

        static Config suggested() {
            int cpu = Runtime.getRuntime().availableProcessors();
            int intra = Math.min(cpu, 16);
            return new Config(intra, 1, "SEQUENTIAL", "ENABLE_ALL", true, true, true);
        }

        static Config fromDiscoveryJson(Path path) throws IOException {
            JsonNode root = MAPPER.readTree(path.toFile());
            JsonNode best = root.path("best");

            int intra = intValue(best, "intra_op", suggested().intraOp);
            int inter = intValue(best, "inter_op", 1);
            String executionMode = textValue(best, "execution_mode", "SEQUENTIAL");
            String graphOpt = textValue(best, "graph_opt", "ENABLE_ALL");
            boolean cpuMemArena = boolValue(best, "cpu_mem_arena", true);
            boolean memPattern = boolValue(best, "mem_pattern", true);
            boolean allowSpinning = boolValue(best, "allow_spinning", true);
            return new Config(intra, inter, executionMode, graphOpt, cpuMemArena, memPattern, allowSpinning);
        }

        OrtSession.SessionOptions toSessionOptions() throws OrtException {
            OrtSession.SessionOptions options = new OrtSession.SessionOptions();
            options.setIntraOpNumThreads(intraOp);
            options.setInterOpNumThreads(interOp);

            if ("PARALLEL".equalsIgnoreCase(executionMode)) {
                options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.PARALLEL);
            } else {
                options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
            }

            if ("ENABLE_ALL".equalsIgnoreCase(graphOpt)) {
                options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            } else {
                options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.EXTENDED_OPT);
            }

            try {
                options.setCPUArenaAllocator(cpuMemArena);
            } catch (Throwable ignored) {
                // older runtimes may not expose this
            }

            try {
                options.setMemoryPatternOptimization(memPattern);
            } catch (Throwable ignored) {
                // older runtimes may not expose this
            }

            options.addConfigEntry("session.intra_op.allow_spinning", allowSpinning ? "1" : "0");
            options.addConfigEntry("session.inter_op.allow_spinning", allowSpinning ? "1" : "0");
            return options;
        }

        private static int intValue(JsonNode node, String field, int def) {
            JsonNode v = node.get(field);
            if (v == null || v.isNull()) {
                return def;
            }
            return v.asInt(def);
        }

        private static String textValue(JsonNode node, String field, String def) {
            JsonNode v = node.get(field);
            if (v == null || v.isNull()) {
                return def;
            }
            return v.asText(def);
        }

        private static boolean boolValue(JsonNode node, String field, boolean def) {
            JsonNode v = node.get(field);
            if (v == null || v.isNull()) {
                return def;
            }
            if (v.isBoolean()) {
                return v.asBoolean(def);
            }
            if (v.isTextual()) {
                String text = v.asText().trim().toLowerCase(Locale.ROOT);
                return text.equals("1") || text.equals("true") || text.equals("yes") || text.equals("y") || text.equals("on");
            }
            if (v.isNumber()) {
                return v.asInt(0) != 0;
            }
            return def;
        }
    }

    private static class AudioData {
        final float[] samples;
        final int sampleRate;
        final double durationSeconds;

        private AudioData(float[] samples, int sampleRate) {
            this.samples = samples;
            this.sampleRate = sampleRate;
            this.durationSeconds = samples.length / (double) sampleRate;
        }

        static AudioData load16kMono(Path path) throws IOException {
            try (AudioInputStream input = AudioSystem.getAudioInputStream(new BufferedInputStream(new FileInputStream(path.toFile())))) {
                AudioFormat base = input.getFormat();
                AudioFormat decoded = new AudioFormat(
                        AudioFormat.Encoding.PCM_SIGNED,
                        base.getSampleRate(),
                        16,
                        base.getChannels(),
                        base.getChannels() * 2,
                        base.getSampleRate(),
                        false
                );

                try (AudioInputStream pcmStream = AudioSystem.getAudioInputStream(decoded, input)) {
                    byte[] audioBytes = pcmStream.readAllBytes();
                    float[] mono = decodeToMono(audioBytes, decoded);
                    int sr = (int) decoded.getSampleRate();
                    if (sr != 16000) {
                        mono = Resampler.resampleLinear(mono, sr, 16000);
                        sr = 16000;
                    }
                    return new AudioData(mono, sr);
                }
            } catch (UnsupportedAudioFileException e) {
                throw new IOException("Unsupported audio format for " + path + ". Add audio SPI codecs for MP3/FLAC.", e);
            }
        }

        private static float[] decodeToMono(byte[] audioBytes, AudioFormat format) {
            int channels = format.getChannels();
            int frameSize = format.getFrameSize();
            int totalFrames = audioBytes.length / frameSize;
            float[] mono = new float[totalFrames];

            for (int frame = 0; frame < totalFrames; frame++) {
                int frameOffset = frame * frameSize;
                float sum = 0.0f;
                for (int ch = 0; ch < channels; ch++) {
                    int sampleOffset = frameOffset + ch * 2;
                    int low = audioBytes[sampleOffset] & 0xFF;
                    int high = audioBytes[sampleOffset + 1];
                    int sample = (high << 8) | low;
                    float value = sample / 32768.0f;
                    sum += value;
                }
                mono[frame] = sum / channels;
            }
            return mono;
        }
    }

    private static class Resampler {
        static float[] resampleLinear(float[] input, int srIn, int srOut) {
            if (srIn == srOut) {
                return input;
            }
            double ratio = (double) srOut / srIn;
            int nOut = (int) Math.round(input.length * ratio);
            float[] output = new float[nOut];
            for (int i = 0; i < nOut; i++) {
                double srcPos = i / ratio;
                int idx = (int) Math.floor(srcPos);
                double frac = srcPos - idx;
                float v0 = input[Math.min(idx, input.length - 1)];
                float v1 = input[Math.min(idx + 1, input.length - 1)];
                output[i] = (float) (v0 + (v1 - v0) * frac);
            }
            return output;
        }
    }

    private static class WhisperFeatureExtractor {
        private static final int SAMPLE_RATE = 16000;
        private static final int N_FFT = 400;
        private static final int HOP_LENGTH = 160;
        private static final int WIN_LENGTH = 400;
        private static final int N_MELS = 80;
        private static final int N_FRAMES = (SAMPLE_RATE * CHUNK_SECONDS) / HOP_LENGTH;

        static float[][] logMelSpectrogram(float[] audio, int sampleRate) {
            if (sampleRate != SAMPLE_RATE) {
                throw new IllegalArgumentException("Expected 16kHz audio. Got " + sampleRate);
            }

            float[] padded = padAudio(audio, N_FFT / 2);
            int frameCount = 1 + (padded.length - N_FFT) / HOP_LENGTH;
            double[] window = hannWindow(WIN_LENGTH);
            double[][] melFilter = melFilterBank();

            float[][] mel = new float[N_MELS][frameCount];
            for (int frame = 0; frame < frameCount; frame++) {
                int offset = frame * HOP_LENGTH;
                double[] frameData = new double[N_FFT];
                for (int i = 0; i < WIN_LENGTH; i++) {
                    frameData[i] = padded[offset + i] * window[i];
                }
                double[] power = powerSpectrum(frameData);
                for (int m = 0; m < N_MELS; m++) {
                    double sum = 0.0;
                    for (int k = 0; k < power.length; k++) {
                        sum += power[k] * melFilter[m][k];
                    }
                    mel[m][frame] = (float) sum;
                }
            }

            float[][] logMel = new float[N_MELS][frameCount];
            float maxVal = Float.NEGATIVE_INFINITY;
            for (int m = 0; m < N_MELS; m++) {
                for (int t = 0; t < frameCount; t++) {
                    float v = (float) Math.log10(Math.max(mel[m][t], 1e-10));
                    logMel[m][t] = v;
                    if (v > maxVal) {
                        maxVal = v;
                    }
                }
            }

            float minVal = maxVal - 8.0f;
            for (int m = 0; m < N_MELS; m++) {
                for (int t = 0; t < frameCount; t++) {
                    float v = Math.max(logMel[m][t], minVal);
                    logMel[m][t] = (v + 4.0f) / 4.0f;
                }
            }

            return trimOrPadFrames(logMel, frameCount);
        }

        private static float[][] trimOrPadFrames(float[][] logMel, int frameCount) {
            if (frameCount == N_FRAMES) {
                return logMel;
            }
            float[][] out = new float[N_MELS][N_FRAMES];
            int copyFrames = Math.min(frameCount, N_FRAMES);
            for (int m = 0; m < N_MELS; m++) {
                System.arraycopy(logMel[m], 0, out[m], 0, copyFrames);
                if (copyFrames < N_FRAMES) {
                    float padVal = logMel[m][Math.max(0, copyFrames - 1)];
                    for (int t = copyFrames; t < N_FRAMES; t++) {
                        out[m][t] = padVal;
                    }
                }
            }
            return out;
        }

        private static float[] padAudio(float[] audio, int pad) {
            if (pad <= 0) {
                return audio;
            }
            float[] padded = new float[audio.length + 2 * pad];
            System.arraycopy(audio, 0, padded, pad, audio.length);
            // reflect padding (like librosa/torch when center=True)
            for (int i = 0; i < pad; i++) {
                int leftSrc = Math.min(audio.length - 1, i + 1);
                int rightSrc = Math.max(0, audio.length - 2 - i);
                padded[pad - 1 - i] = audio[leftSrc];
                padded[pad + audio.length + i] = audio[rightSrc];
            }
            return padded;
        }

        private static double[] hannWindow(int n) {
            double[] window = new double[n];
            for (int i = 0; i < n; i++) {
                window[i] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * i / n));
            }
            return window;
        }

        private static double[] powerSpectrum(double[] frame) {
            int n = frame.length;
            int bins = n / 2 + 1;
            double[] power = new double[bins];
            for (int k = 0; k < bins; k++) {
                double re = 0.0;
                double im = 0.0;
                for (int t = 0; t < n; t++) {
                    double angle = 2.0 * Math.PI * k * t / n;
                    re += frame[t] * Math.cos(angle);
                    im -= frame[t] * Math.sin(angle);
                }
                power[k] = re * re + im * im;
            }
            return power;
        }

        private static double[][] melFilterBank() {
            int nFft = N_FFT;
            int nMels = N_MELS;
            double fMin = 0.0;
            double fMax = SAMPLE_RATE / 2.0;

            double[] melPoints = new double[nMels + 2];
            double melMin = hzToMelSlaney(fMin);
            double melMax = hzToMelSlaney(fMax);
            for (int i = 0; i < melPoints.length; i++) {
                melPoints[i] = melMin + (melMax - melMin) * i / (melPoints.length - 1);
            }

            double[] hz = new double[melPoints.length];
            for (int i = 0; i < hz.length; i++) {
                hz[i] = melToHzSlaney(melPoints[i]);
            }

            int[] bins = new int[hz.length];
            for (int i = 0; i < bins.length; i++) {
                bins[i] = (int) Math.floor((nFft + 1) * hz[i] / SAMPLE_RATE);
            }

            int nFftBins = nFft / 2 + 1;
            double[][] filter = new double[nMels][nFftBins];
            for (int m = 0; m < nMels; m++) {
                int left = bins[m];
                int center = bins[m + 1];
                int right = bins[m + 2];

                for (int k = left; k < center; k++) {
                    if (k >= 0 && k < nFftBins) {
                        filter[m][k] = (k - left) / (double) (center - left);
                    }
                }
                for (int k = center; k < right; k++) {
                    if (k >= 0 && k < nFftBins) {
                        filter[m][k] = (right - k) / (double) (right - center);
                    }
                }

                // Slaney-style normalization
                double enorm = 2.0 / (hz[m + 2] - hz[m]);
                for (int k = 0; k < nFftBins; k++) {
                    filter[m][k] *= enorm;
                }
            }
            return filter;
        }

        private static double hzToMelSlaney(double hz) {
            double fMin = 0.0;
            double fSp = 200.0 / 3.0;
            double mels = (hz - fMin) / fSp;
            double minLogHz = 1000.0;
            double minLogMel = (minLogHz - fMin) / fSp;
            double logStep = Math.log(6.4) / 27.0;
            if (hz >= minLogHz) {
                mels = minLogMel + Math.log(hz / minLogHz) / logStep;
            }
            return mels;
        }

        private static double melToHzSlaney(double mel) {
            double fMin = 0.0;
            double fSp = 200.0 / 3.0;
            double minLogHz = 1000.0;
            double minLogMel = (minLogHz - fMin) / fSp;
            double logStep = Math.log(6.4) / 27.0;
            if (mel >= minLogMel) {
                return minLogHz * Math.exp(logStep * (mel - minLogMel));
            }
            return fMin + fSp * mel;
        }
    }

    private static class WhisperOnnxModel implements AutoCloseable {
        private final OrtEnvironment env;
        private final OrtSession encoder;
        private final String encoderInput;
        private final String encoderOutput;
        private final DecoderSpec decoder;
        private final DecoderSpec decoderWithPast;
        private boolean pastDisabled = false;

        private WhisperOnnxModel(OrtEnvironment env, OrtSession encoder, String encoderInput, String encoderOutput,
                                 DecoderSpec decoder, DecoderSpec decoderWithPast) {
            this.env = env;
            this.encoder = encoder;
            this.encoderInput = encoderInput;
            this.encoderOutput = encoderOutput;
            this.decoder = decoder;
            this.decoderWithPast = decoderWithPast;
        }

        static WhisperOnnxModel load(OrtEnvironment env, OrtSession.SessionOptions options, Path onnxDir) throws OrtException {
            Path encoderPath = onnxDir.resolve("encoder_model.onnx");
            Path decoderPath = onnxDir.resolve("decoder_model.onnx");
            Path decoderWithPastPath = onnxDir.resolve("decoder_with_past_model.onnx");
            if (!Files.exists(encoderPath) || !Files.exists(decoderPath)) {
                throw new IllegalStateException("Missing ONNX files in " + onnxDir +
                        ". Expect encoder_model.onnx and decoder_model.onnx.");
            }

            OrtSession encoder = env.createSession(encoderPath.toString(), options);
            OrtSession decoderSession = env.createSession(decoderPath.toString(), options);

            String encoderInput = pickName(encoder.getInputNames(), "input_features");
            String encoderOutput = pickName(encoder.getOutputNames(), "last_hidden_state");

            DecoderSpec decoder = DecoderSpec.fromSession(decoderSession, true);
            DecoderSpec decoderWithPast = null;
            if (Files.exists(decoderWithPastPath)) {
                OrtSession decoderWithPastSession = env.createSession(decoderWithPastPath.toString(), options);
                decoderWithPast = DecoderSpec.fromSession(decoderWithPastSession, false);
            }

            return new WhisperOnnxModel(env, encoder, encoderInput, encoderOutput, decoder, decoderWithPast);
        }

        int[] generateGreedy(float[][] features, Tokenizer tokenizer, String language, String task, int maxNewTokens, boolean noTimestampsToken) throws OrtException {
            if (!pastDisabled && decoderWithPast != null && decoderWithPast.supportsPast()) {
                try {
                    return generateGreedyWithPast(features, tokenizer, language, task, maxNewTokens, noTimestampsToken);
                } catch (OrtException e) {
                    pastDisabled = true;
                    System.err.println("Decoder-with-past disabled due to ORT error: " + e.getMessage());
                    return generateGreedyNoPast(features, tokenizer, language, task, maxNewTokens, noTimestampsToken);
                }
            }
            return generateGreedyNoPast(features, tokenizer, language, task, maxNewTokens, noTimestampsToken);
        }

        boolean hasDecoderWithPast() {
            return decoderWithPast != null && decoderWithPast.supportsPast();
        }

        void printDecoderWithPastInfo(LogSink sink) {
            if (decoderWithPast == null) {
                log(sink, "  decoder_with_past_io: not available");
                return;
            }
            try {
                log(sink, "  decoder_with_past_io:");
                Map<String, ai.onnxruntime.NodeInfo> inputs = decoderWithPast.session.getInputInfo();
                for (Map.Entry<String, ai.onnxruntime.NodeInfo> entry : inputs.entrySet()) {
                    ai.onnxruntime.ValueInfo info = entry.getValue().getInfo();
                    if (info instanceof ai.onnxruntime.TensorInfo) {
                        ai.onnxruntime.TensorInfo t = (ai.onnxruntime.TensorInfo) info;
                        log(sink, "    input " + entry.getKey() + " : " + t.type + " " + Arrays.toString(t.getShape()));
                    } else {
                        log(sink, "    input " + entry.getKey() + " : " + info);
                    }
                }
                Map<String, ai.onnxruntime.NodeInfo> outputs = decoderWithPast.session.getOutputInfo();
                for (Map.Entry<String, ai.onnxruntime.NodeInfo> entry : outputs.entrySet()) {
                    ai.onnxruntime.ValueInfo info = entry.getValue().getInfo();
                    if (info instanceof ai.onnxruntime.TensorInfo) {
                        ai.onnxruntime.TensorInfo t = (ai.onnxruntime.TensorInfo) info;
                        log(sink, "    output " + entry.getKey() + " : " + t.type + " " + Arrays.toString(t.getShape()));
                    } else {
                        log(sink, "    output " + entry.getKey() + " : " + info);
                    }
                }
            } catch (OrtException e) {
                log(sink, "  decoder_with_past_io: failed to read (" + e.getMessage() + ")");
            }
        }

        private int[] generateGreedyNoPast(float[][] features, Tokenizer tokenizer, String language, String task, int maxNewTokens, boolean noTimestampsToken) throws OrtException {
            EncoderOutput encoded = encode(features);

            List<Integer> prompt = tokenizer.buildPrompt(language, task, noTimestampsToken);
            List<Integer> tokens = new ArrayList<>(prompt);

            OnnxTensor encoderMaskTensor = null;
            try (OnnxTensor encoderHiddenTensor = OnnxTensor.createTensor(env, encoded.hidden)) {
                if (decoder.encoderAttentionMask != null) {
                    encoderMaskTensor = createInt64Tensor(env, makeOnesLong(1, encoded.seqLen));
                }

                for (int step = 0; step < maxNewTokens; step++) {
                    long[][] inputIds = new long[1][tokens.size()];
                    for (int i = 0; i < tokens.size(); i++) {
                        inputIds[0][i] = tokens.get(i);
                    }

                    Map<String, OnnxTensor> inputs = new HashMap<>();
                    OnnxTensor decoderMaskTensor = null;
                    try (OnnxTensor inputIdsTensor = createInt64Tensor(env, inputIds)) {
                        inputs.put(decoder.inputIds, inputIdsTensor);
                        inputs.put(decoder.encoderHidden, encoderHiddenTensor);

                        if (decoder.decoderAttentionMask != null) {
                            long[][] mask = makeOnesLong(1, tokens.size());
                            decoderMaskTensor = createInt64Tensor(env, mask);
                            inputs.put(decoder.decoderAttentionMask, decoderMaskTensor);
                        }
                        if (decoder.encoderAttentionMask != null && encoderMaskTensor != null) {
                            inputs.put(decoder.encoderAttentionMask, encoderMaskTensor);
                        }

                        try (Result decResult = decoder.session.run(inputs)) {
                            float[][][] logits = (float[][][]) decResult.get(decoder.logitsOutput).get().getValue();
                            float[] lastLogits = logits[0][logits[0].length - 1];
                            int nextId = argmax(lastLogits);
                            tokens.add(nextId);
                            if (nextId == tokenizer.eosTokenId) {
                                break;
                            }
                        }
                    } finally {
                        if (decoderMaskTensor != null) {
                            decoderMaskTensor.close();
                        }
                    }
                }
            } finally {
                if (encoderMaskTensor != null) {
                    encoderMaskTensor.close();
                }
            }

            return tokens.stream().mapToInt(Integer::intValue).toArray();
        }

        private int[] generateGreedyWithPast(float[][] features, Tokenizer tokenizer, String language, String task, int maxNewTokens, boolean noTimestampsToken) throws OrtException {
            if (decoderWithPast == null) {
                return generateGreedyNoPast(features, tokenizer, language, task, maxNewTokens, noTimestampsToken);
            }

            EncoderOutput encoded = encode(features);
            List<Integer> prompt = tokenizer.buildPrompt(language, task, noTimestampsToken);
            List<Integer> tokens = new ArrayList<>(prompt);

            Map<String, OnnxTensor> past = decoderWithPast.createEmptyPast(env);
            if (past == null) {
                return generateGreedyNoPast(features, tokenizer, language, task, maxNewTokens, noTimestampsToken);
            }

            OnnxTensor encoderMaskTensor = null;
            try (OnnxTensor encoderHiddenTensor = OnnxTensor.createTensor(env, encoded.hidden)) {
                if (decoderWithPast.encoderAttentionMask != null) {
                    encoderMaskTensor = createInt64Tensor(env, makeOnesLong(1, encoded.seqLen));
                }

                int generated = 0;
                Integer nextId = null;
                boolean firstStep = true;

                while (generated < maxNewTokens) {
                    long[][] inputIds;
                    if (firstStep) {
                        inputIds = new long[1][tokens.size()];
                        for (int i = 0; i < tokens.size(); i++) {
                            inputIds[0][i] = tokens.get(i);
                        }
                    } else {
                        inputIds = new long[][]{{nextId}};
                    }

                    int pastLength = pastSequenceLength(past);
                    int maskLen = pastLength + inputIds[0].length;

                    Map<String, OnnxTensor> inputs = new HashMap<>();
                    OnnxTensor decoderMaskTensor = null;
                    try (OnnxTensor inputIdsTensor = createInt64Tensor(env, inputIds)) {
                        inputs.put(decoderWithPast.inputIds, inputIdsTensor);
                        inputs.put(decoderWithPast.encoderHidden, encoderHiddenTensor);
                        inputs.putAll(past);

                        if (decoderWithPast.decoderAttentionMask != null) {
                            long[][] mask = makeOnesLong(1, Math.max(maskLen, inputIds[0].length));
                            decoderMaskTensor = createInt64Tensor(env, mask);
                            inputs.put(decoderWithPast.decoderAttentionMask, decoderMaskTensor);
                        }
                        if (decoderWithPast.encoderAttentionMask != null && encoderMaskTensor != null) {
                            inputs.put(decoderWithPast.encoderAttentionMask, encoderMaskTensor);
                        }

                        if (firstStep && !decoderWithPast.validateInputTypes(inputs)) {
                            pastDisabled = true;
                            System.err.println("Decoder-with-past disabled due to input type mismatch.");
                            return generateGreedyNoPast(features, tokenizer, language, task, maxNewTokens, noTimestampsToken);
                        }

                        try (Result decResult = decoderWithPast.session.run(inputs)) {
                            float[][][] logits = (float[][][]) decResult.get(decoderWithPast.logitsOutput).get().getValue();
                            float[] lastLogits = logits[0][logits[0].length - 1];
                            nextId = argmax(lastLogits);
                            tokens.add(nextId);
                            generated++;

                            Map<String, OnnxTensor> newPast = decoderWithPast.extractPast(decResult, env);
                            closePast(past);
                            past = newPast != null ? newPast : past;

                            if (nextId == tokenizer.eosTokenId) {
                                break;
                            }
                        }
                    } finally {
                        if (decoderMaskTensor != null) {
                            decoderMaskTensor.close();
                        }
                    }

                    firstStep = false;
                }
            } finally {
                if (encoderMaskTensor != null) {
                    encoderMaskTensor.close();
                }
                closePast(past);
            }

            return tokens.stream().mapToInt(Integer::intValue).toArray();
        }

        private EncoderOutput encode(float[][] features) throws OrtException {
            float[][][] input = new float[1][features.length][features[0].length];
            for (int m = 0; m < features.length; m++) {
                System.arraycopy(features[m], 0, input[0][m], 0, features[m].length);
            }

            try (OnnxTensor inputTensor = OnnxTensor.createTensor(env, input);
                 Result encResult = encoder.run(Collections.singletonMap(encoderInput, inputTensor))) {
                float[][][] encoderHidden = (float[][][]) encResult.get(encoderOutput).get().getValue();
                int encoderSeqLen = encoderHidden[0].length;
                return new EncoderOutput(encoderHidden, encoderSeqLen);
            }
        }

        private static String pickName(Set<String> names, String contains) {
            for (String name : names) {
                if (name.toLowerCase(Locale.ROOT).contains(contains)) {
                    return name;
                }
            }
            return names.iterator().next();
        }

        private static String pickOptionalName(Set<String> names, String contains) {
            for (String name : names) {
                if (name.toLowerCase(Locale.ROOT).contains(contains)) {
                    return name;
                }
            }
            return null;
        }

        private static long[][] makeOnesLong(int batch, int size) {
            long[][] mask = new long[batch][size];
            for (int i = 0; i < batch; i++) {
                for (int j = 0; j < size; j++) {
                    mask[i][j] = 1L;
                }
            }
            return mask;
        }

        private static OnnxTensor createInt64Tensor(OrtEnvironment env, long[][] data) throws OrtException {
            int rows = data.length;
            int cols = rows > 0 ? data[0].length : 0;
            if (rows <= 0 || cols <= 0) {
                throw new OrtException("Invalid int64 tensor shape: [" + rows + "," + cols + "]");
            }
            int len = rows * cols;
            ByteBuffer buffer = ByteBuffer.allocateDirect(len * Long.BYTES).order(ByteOrder.nativeOrder());
            LongBuffer longBuffer = buffer.asLongBuffer();
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    longBuffer.put(data[r][c]);
                }
            }
            return OnnxTensor.createTensor(env, buffer, new long[]{rows, cols}, ai.onnxruntime.OnnxJavaType.INT64);
        }

        private static int pastSequenceLength(Map<String, OnnxTensor> past) {
            if (past == null || past.isEmpty()) {
                return 0;
            }
            OnnxTensor tensor = past.values().iterator().next();
            long[] shape = tensor.getInfo().getShape();
            if (shape.length >= 2) {
                int idx = shape.length - 2;
                if (shape[idx] > 0) {
                    return (int) shape[idx];
                }
            }
            return 0;
        }

        private static void closePast(Map<String, OnnxTensor> past) {
            if (past == null) {
                return;
            }
            for (OnnxTensor tensor : past.values()) {
                try {
                    tensor.close();
                } catch (Exception ignored) {
                    // ignore
                }
            }
        }

        private static int argmax(float[] values) {
            int best = 0;
            float bestVal = values[0];
            for (int i = 1; i < values.length; i++) {
                if (values[i] > bestVal) {
                    bestVal = values[i];
                    best = i;
                }
            }
            return best;
        }

        @Override
        public void close() throws Exception {
            decoder.session.close();
            if (decoderWithPast != null) {
                decoderWithPast.session.close();
            }
            encoder.close();
        }

        private static class EncoderOutput {
            final float[][][] hidden;
            final int seqLen;

            EncoderOutput(float[][][] hidden, int seqLen) {
                this.hidden = hidden;
                this.seqLen = seqLen;
            }
        }

        private static class DecoderSpec {
            final OrtSession session;
            final String inputIds;
            final String encoderHidden;
            final String decoderAttentionMask;
            final String encoderAttentionMask;
            final String logitsOutput;
            final List<String> pastInputNames;
            final List<String> pastOutputNames;
            final Map<String, long[]> pastInputShapes;
            final Map<String, ai.onnxruntime.OnnxJavaType> pastInputTypes;

            private DecoderSpec(OrtSession session, String inputIds, String encoderHidden,
                                String decoderAttentionMask, String encoderAttentionMask, String logitsOutput,
                                List<String> pastInputNames, List<String> pastOutputNames,
                                Map<String, long[]> pastInputShapes, Map<String, ai.onnxruntime.OnnxJavaType> pastInputTypes) {
                this.session = session;
                this.inputIds = inputIds;
                this.encoderHidden = encoderHidden;
                this.decoderAttentionMask = decoderAttentionMask;
                this.encoderAttentionMask = encoderAttentionMask;
                this.logitsOutput = logitsOutput;
                this.pastInputNames = pastInputNames;
                this.pastOutputNames = pastOutputNames;
                this.pastInputShapes = pastInputShapes;
                this.pastInputTypes = pastInputTypes;
            }

            static DecoderSpec fromSession(OrtSession session, boolean requireEncoderHidden) throws OrtException {
                Set<String> inputNames = session.getInputNames();
                Set<String> outputNames = session.getOutputNames();

                String inputIds = pickName(inputNames, "input_ids");
                String encoderHidden = requireEncoderHidden
                        ? pickName(inputNames, "encoder_hidden")
                        : pickOptionalName(inputNames, "encoder_hidden");
                String decoderAttentionMask = pickOptionalName(inputNames, "decoder_attention_mask");
                String encoderAttentionMask = pickOptionalName(inputNames, "encoder_attention_mask");
                String logitsOutput = pickName(outputNames, "logits");

                List<String> pastInputs = new ArrayList<>();
                Map<String, long[]> pastShapes = new HashMap<>();
                Map<String, ai.onnxruntime.OnnxJavaType> pastTypes = new HashMap<>();
                Map<String, ai.onnxruntime.NodeInfo> inputInfo = session.getInputInfo();
                inputInfo.forEach((name, info) -> {
                    if (name.equals(inputIds) || name.equals(encoderHidden) ||
                            name.equals(decoderAttentionMask) || name.equals(encoderAttentionMask)) {
                        return;
                    }
                    if (isPastName(name)) {
                        pastInputs.add(name);
                        if (info.getInfo() instanceof ai.onnxruntime.TensorInfo) {
                            ai.onnxruntime.TensorInfo tInfo = (ai.onnxruntime.TensorInfo) info.getInfo();
                            pastShapes.put(name, tInfo.getShape());
                            pastTypes.put(name, tInfo.type);
                        }
                    }
                });

                List<String> pastOutputs = new ArrayList<>();
                for (String output : outputNames) {
                    if (output.equals(logitsOutput)) {
                        continue;
                    }
                    if (isPastName(output) || output.toLowerCase(Locale.ROOT).contains("present")) {
                        pastOutputs.add(output);
                    }
                }

                Collections.sort(pastInputs);
                Collections.sort(pastOutputs);

                return new DecoderSpec(session, inputIds, encoderHidden, decoderAttentionMask,
                        encoderAttentionMask, logitsOutput, pastInputs, pastOutputs, pastShapes, pastTypes);
            }

            boolean supportsPast() {
                if (pastInputNames.isEmpty() || pastOutputNames.isEmpty()) {
                    return false;
                }
                if (encoderHidden == null || encoderHidden.isEmpty()) {
                    return false;
                }
                for (String name : pastInputNames) {
                    ai.onnxruntime.OnnxJavaType type = pastInputTypes.get(name);
                    if (type == null) {
                        return false;
                    }
                    if (!(type == ai.onnxruntime.OnnxJavaType.FLOAT || type == ai.onnxruntime.OnnxJavaType.INT64)) {
                        return false;
                    }
                }
                return true;
            }

            boolean validateInputTypes(Map<String, OnnxTensor> inputs) {
                try {
                    Map<String, ai.onnxruntime.NodeInfo> info = session.getInputInfo();
                    for (Map.Entry<String, OnnxTensor> entry : inputs.entrySet()) {
                        String name = entry.getKey();
                        OnnxTensor tensor = entry.getValue();
                        ai.onnxruntime.NodeInfo node = info.get(name);
                        if (node == null || !(node.getInfo() instanceof ai.onnxruntime.TensorInfo)) {
                            continue;
                        }
                        ai.onnxruntime.TensorInfo tInfo = (ai.onnxruntime.TensorInfo) node.getInfo();
                        ai.onnxruntime.OnnxJavaType expected = tInfo.type;
                        ai.onnxruntime.OnnxJavaType actual = tensor.getInfo().type;
                        if (expected != actual) {
                            return false;
                        }
                    }
                } catch (OrtException e) {
                    System.err.println("Failed to validate input types: " + e.getMessage());
                    return false;
                }
                return true;
            }

            Map<String, OnnxTensor> createEmptyPast(OrtEnvironment env) throws OrtException {
                if (!supportsPast()) {
                    return null;
                }
                Map<String, OnnxTensor> past = new HashMap<>();
                for (String name : pastInputNames) {
                    long[] shape = pastInputShapes.get(name);
                    ai.onnxruntime.OnnxJavaType type = pastInputTypes.get(name);
                    if (shape == null || type == null) {
                        return null;
                    }
                    long[] normalized = normalizeShape(shape);
                    OnnxTensor tensor = createZeroTensor(env, type, normalized);
                    if (tensor == null) {
                        return null;
                    }
                    past.put(name, tensor);
                }
                return past;
            }

            Map<String, OnnxTensor> extractPast(Result result, OrtEnvironment env) throws OrtException {
                if (pastInputNames.size() != pastOutputNames.size()) {
                    return null;
                }
                Map<String, OnnxTensor> newPast = new HashMap<>();
                for (int i = 0; i < pastInputNames.size(); i++) {
                    String inputName = pastInputNames.get(i);
                    String outputName = pastOutputNames.get(i);
                    java.util.Optional<ai.onnxruntime.OnnxValue> opt = result.get(outputName);
                    if (opt.isEmpty()) {
                        return null;
                    }
                    OnnxTensor outputTensor = (OnnxTensor) opt.get();
                    if (outputTensor == null) {
                        return null;
                    }
                    Object value = outputTensor.getValue();
                    newPast.put(inputName, OnnxTensor.createTensor(env, value));
                }
                return newPast;
            }

            private static boolean isPastName(String name) {
                String lower = name.toLowerCase(Locale.ROOT);
                return lower.contains("past") || lower.contains("key_values") || lower.contains("cache") || lower.contains("present");
            }

            private static long[] normalizeShape(long[] shape) {
                long[] normalized = new long[shape.length];
                for (int i = 0; i < shape.length; i++) {
                    long dim = shape[i];
                    normalized[i] = dim <= 0 ? 1 : dim;
                }
                return normalized;
            }

            private static OnnxTensor createZeroTensor(OrtEnvironment env, ai.onnxruntime.OnnxJavaType type, long[] shape)
                    throws OrtException {
                long size = 1;
                for (long dim : shape) {
                    size *= dim;
                }
                if (size > Integer.MAX_VALUE) {
                    return null;
                }
                int len = (int) Math.max(1, size);
                if (type == ai.onnxruntime.OnnxJavaType.FLOAT) {
                    FloatBuffer buffer = FloatBuffer.allocate(len);
                    return OnnxTensor.createTensor(env, buffer, shape);
                }
                if (type == ai.onnxruntime.OnnxJavaType.INT64) {
                    ByteBuffer buffer = ByteBuffer.allocateDirect(len * Long.BYTES).order(ByteOrder.nativeOrder());
                    return OnnxTensor.createTensor(env, buffer, shape, ai.onnxruntime.OnnxJavaType.INT64);
                }
                return null;
            }
        }
    }

    private static class Tokenizer {
        final Map<Integer, String> idToToken;
        final Set<Integer> specialTokenIds;
        final int eosTokenId;
        final int decoderStartTokenId;
        final int timestampBegin;
        final Map<String, Integer> langToId;
        final Map<String, Integer> taskToId;
        final Map<Integer, Integer> unicodeToByte;

        private Tokenizer(Map<Integer, String> idToToken,
                          Set<Integer> specialTokenIds,
                          int eosTokenId,
                          int decoderStartTokenId,
                          int timestampBegin,
                          Map<String, Integer> langToId,
                          Map<String, Integer> taskToId,
                          Map<Integer, Integer> unicodeToByte) {
            this.idToToken = idToToken;
            this.specialTokenIds = specialTokenIds;
            this.eosTokenId = eosTokenId;
            this.decoderStartTokenId = decoderStartTokenId;
            this.timestampBegin = timestampBegin;
            this.langToId = langToId;
            this.taskToId = taskToId;
            this.unicodeToByte = unicodeToByte;
        }

        static Tokenizer load(Path modelDir, Config cfg) throws IOException {
            Map<Integer, String> idToToken = new HashMap<>();
            Map<Integer, Integer> unicodeToByte = ByteEncoder.unicodeToByte();
            Map<String, Integer> langToId = new HashMap<>();
            Map<String, Integer> taskToId = new HashMap<>();
            Set<Integer> specialIds = new HashSet<>();

            Path tokenizerJson = modelDir.resolve("tokenizer.json");
            if (Files.exists(tokenizerJson)) {
                JsonNode root = MAPPER.readTree(tokenizerJson.toFile());
                JsonNode model = root.path("model");
                JsonNode vocab = model.path("vocab");
                if (vocab.isObject()) {
                    vocab.fields().forEachRemaining(entry -> {
                        int id = entry.getValue().asInt();
                        idToToken.put(id, entry.getKey());
                    });
                }
            }

            Path vocabJson = modelDir.resolve("vocab.json");
            if (idToToken.isEmpty() && Files.exists(vocabJson)) {
                JsonNode vocab = MAPPER.readTree(vocabJson.toFile());
                vocab.fields().forEachRemaining(entry -> {
                    int id = entry.getValue().asInt();
                    idToToken.put(id, entry.getKey());
                });
            }

            Path addedTokens = modelDir.resolve("added_tokens.json");
            if (Files.exists(addedTokens)) {
                JsonNode added = MAPPER.readTree(addedTokens.toFile());
                if (added.isObject()) {
                    added.fields().forEachRemaining(entry -> {
                        int id = entry.getValue().asInt();
                        idToToken.putIfAbsent(id, entry.getKey());
                    });
                }
            }

            int eos = -1;
            int decoderStart = -1;
            int timestampBegin = -1;

            Path tokenizerConfig = modelDir.resolve("tokenizer_config.json");
            if (Files.exists(tokenizerConfig)) {
                JsonNode cfgNode = MAPPER.readTree(tokenizerConfig.toFile());
                eos = cfgNode.path("eos_token_id").asInt(-1);
                decoderStart = cfgNode.path("decoder_start_token_id").asInt(-1);
                timestampBegin = cfgNode.path("timestamp_begin").asInt(-1);
                if (timestampBegin < 0) {
                    timestampBegin = cfgNode.path("timestamp_begin_id").asInt(-1);
                }

                JsonNode addedDecoder = cfgNode.path("added_tokens_decoder");
                if (addedDecoder.isObject()) {
                    addedDecoder.fields().forEachRemaining(entry -> {
                        int id = Integer.parseInt(entry.getKey());
                        String content = entry.getValue().path("content").asText();
                        if (!content.isEmpty()) {
                            idToToken.putIfAbsent(id, content);
                        }
                    });
                }

                JsonNode langNode = cfgNode.path("lang_to_id");
                if (langNode.isObject()) {
                    langNode.fields().forEachRemaining(entry -> langToId.put(entry.getKey(), entry.getValue().asInt()));
                }

                JsonNode taskNode = cfgNode.path("task_to_id");
                if (taskNode.isObject()) {
                    taskNode.fields().forEachRemaining(entry -> taskToId.put(entry.getKey(), entry.getValue().asInt()));
                }

                addSpecialIds(cfgNode, idToToken, specialIds,
                        "bos_token", "eos_token", "pad_token", "unk_token", "decoder_start_token");

                JsonNode additional = cfgNode.path("additional_special_tokens");
                if (additional.isArray()) {
                    for (JsonNode tokenNode : additional) {
                        int id = tokenIdForString(idToToken, tokenNode.asText());
                        if (id >= 0) {
                            specialIds.add(id);
                        }
                    }
                }
            }

            Path specialTokens = modelDir.resolve("special_tokens_map.json");
            if (Files.exists(specialTokens)) {
                JsonNode special = MAPPER.readTree(specialTokens.toFile());
                addSpecialIds(special, idToToken, specialIds,
                        "bos_token", "eos_token", "pad_token", "unk_token", "decoder_start_token");
                JsonNode additional = special.path("additional_special_tokens");
                if (additional.isArray()) {
                    for (JsonNode tokenNode : additional) {
                        int id = tokenIdForString(idToToken, tokenNode.asText());
                        if (id >= 0) {
                            specialIds.add(id);
                        }
                    }
                }
            }

            if (langToId.isEmpty() || taskToId.isEmpty()) {
                Path specialTokensFile = modelDir.resolve("special_tokens_map.json");
                if (Files.exists(specialTokensFile)) {
                    JsonNode special = MAPPER.readTree(specialTokensFile.toFile());
                    JsonNode additional = special.path("additional_special_tokens");
                    if (additional.isArray()) {
                        for (JsonNode tokenNode : additional) {
                            String token = tokenNode.asText();
                            if (token.startsWith("<|") && token.endsWith("|>")) {
                                String inner = token.substring(2, token.length() - 2);
                                if (inner.equals("transcribe") || inner.equals("translate")) {
                                    int id = tokenIdForString(idToToken, token);
                                    if (id >= 0) {
                                        taskToId.put(inner, id);
                                    }
                                } else if (inner.matches("[a-z]{2,3}")) {
                                    int id = tokenIdForString(idToToken, token);
                                    if (id >= 0) {
                                        langToId.put(inner, id);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (eos < 0) {
                eos = tokenIdForString(idToToken, "<|endoftext|>");
            }
            if (decoderStart < 0) {
                decoderStart = tokenIdForString(idToToken, "<|startoftranscript|>");
            }
            if (timestampBegin < 0) {
                timestampBegin = tokenIdForString(idToToken, "<|0.00|>");
            }
            if (timestampBegin < 0) {
                timestampBegin = findTimestampBegin(idToToken);
            }
            if (timestampBegin < 0) {
                timestampBegin = 50364;
            }

            if (eos >= 0) {
                specialIds.add(eos);
            }
            if (decoderStart >= 0) {
                specialIds.add(decoderStart);
            }

            if (idToToken.isEmpty()) {
                throw new IllegalStateException("Tokenizer vocab not found in " + modelDir);
            }

            return new Tokenizer(idToToken, specialIds, eos, decoderStart, timestampBegin, langToId, taskToId, unicodeToByte);
        }

        List<Integer> buildPrompt(String language, String task, boolean noTimestampsToken) {
            List<Integer> prompt = new ArrayList<>();
            if (decoderStartTokenId >= 0) {
                prompt.add(decoderStartTokenId);
            }
            if (language != null && !language.isEmpty()) {
                Integer langId = langToId.get(language);
                if (langId != null) {
                    prompt.add(langId);
                }
            }
            if (task != null && !task.isEmpty()) {
                Integer taskId = taskToId.get(task);
                if (taskId != null) {
                    prompt.add(taskId);
                }
            }
            if (noTimestampsToken) {
                Integer noTs = taskToId.get("notimestamps");
                if (noTs != null) {
                    prompt.add(noTs);
                } else {
                    int id = tokenIdForString(idToToken, "<|notimestamps|>");
                    if (id >= 0) {
                        prompt.add(id);
                    }
                }
            }
            if (prompt.isEmpty()) {
                if (eosTokenId >= 0) {
                    prompt.add(eosTokenId);
                } else {
                    prompt.add(0);
                }
            }
            return prompt;
        }

        String decode(int[] tokenIds, boolean skipSpecialTokens) {
            StringBuilder sb = new StringBuilder();
            for (int id : tokenIds) {
                if (skipSpecialTokens && (specialTokenIds.contains(id) || isTimestampToken(id))) {
                    continue;
                }
                String token = idToToken.get(id);
                if (token != null) {
                    sb.append(token);
                }
            }
            return ByteEncoder.decode(sb.toString(), unicodeToByte);
        }

        double maxTimestampSeconds(int[] tokenIds) {
            int maxId = -1;
            for (int id : tokenIds) {
                if (isTimestampToken(id)) {
                    maxId = Math.max(maxId, id);
                }
            }
            if (maxId < 0) {
                return 0.0;
            }
            return (maxId - timestampBegin) * TIMESTAMP_PRECISION_S;
        }

        boolean isTimestampToken(int id) {
            return id >= timestampBegin;
        }

        private static void addSpecialIds(JsonNode node, Map<Integer, String> idToToken, Set<Integer> specialIds,
                                          String... fields) {
            for (String field : fields) {
                JsonNode v = node.get(field);
                if (v == null || v.isNull()) {
                    continue;
                }
                String token = v.asText();
                int id = tokenIdForString(idToToken, token);
                if (id >= 0) {
                    specialIds.add(id);
                }
            }
        }

        private static int tokenIdForString(Map<Integer, String> idToToken, String token) {
            if (token == null) {
                return -1;
            }
            for (Map.Entry<Integer, String> entry : idToToken.entrySet()) {
                if (token.equals(entry.getValue())) {
                    return entry.getKey();
                }
            }
            return -1;
        }

        private static int findTimestampBegin(Map<Integer, String> idToToken) {
            int min = Integer.MAX_VALUE;
            for (Map.Entry<Integer, String> entry : idToToken.entrySet()) {
                String token = entry.getValue();
                if (token != null && token.startsWith("<|") && token.endsWith("|>") && token.contains(".")) {
                    String inner = token.substring(2, token.length() - 2);
                    if (inner.matches("\\d+\\.\\d+")) {
                        min = Math.min(min, entry.getKey());
                    }
                }
            }
            return min == Integer.MAX_VALUE ? -1 : min;
        }
    }

    private static class ByteEncoder {
        static Map<Integer, Integer> unicodeToByte() {
            List<Integer> bs = new ArrayList<>();
            for (int i = 33; i <= 126; i++) {
                bs.add(i);
            }
            for (int i = 161; i <= 172; i++) {
                bs.add(i);
            }
            for (int i = 174; i <= 255; i++) {
                bs.add(i);
            }

            List<Integer> cs = new ArrayList<>(bs);
            int n = 0;
            for (int b = 0; b < 256; b++) {
                if (!bs.contains(b)) {
                    bs.add(b);
                    cs.add(256 + n);
                    n++;
                }
            }

            Map<Integer, Integer> unicodeToByte = new HashMap<>();
            for (int i = 0; i < bs.size(); i++) {
                unicodeToByte.put(cs.get(i), bs.get(i));
            }
            return unicodeToByte;
        }

        static String decode(String text, Map<Integer, Integer> unicodeToByte) {
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            text.codePoints().forEach(cp -> {
                Integer b = unicodeToByte.get(cp);
                if (b != null) {
                    baos.write(b);
                }
            });
            return new String(baos.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    private static class SegmentInput {
        final float[] samples;
        final double actualDurationSeconds;

        SegmentInput(float[] samples, double actualDurationSeconds) {
            this.samples = samples;
            this.actualDurationSeconds = actualDurationSeconds;
        }
    }

    private static class SegmentResult {
        final String text;
        final Timings timings;
        final double maxTimestampSeconds;

        SegmentResult(String text, Timings timings, double maxTimestampSeconds) {
            this.text = text;
            this.timings = timings;
            this.maxTimestampSeconds = maxTimestampSeconds;
        }
    }

    private static class Timings {
        final double preprocessS;
        final double modelOnlyS;
        final double decodeS;
        final double endToEndS;

        Timings(double preprocessS, double modelOnlyS, double decodeS) {
            this.preprocessS = preprocessS;
            this.modelOnlyS = modelOnlyS;
            this.decodeS = decodeS;
            this.endToEndS = preprocessS + modelOnlyS + decodeS;
        }
    }

    private static class TranscriptionResult {
        final String text;
        final Timings timings;

        TranscriptionResult(String text, Timings timings) {
            this.text = text;
            this.timings = timings;
        }
    }

    private static class Summary {
        public final Map<String, Object> configUsed;
        public final int nFiles;
        public final StatBlock latencyModelOnlyS;
        public final StatBlock latencyEndToEndS;
        public final Map<String, StatBlock> breakdownS;
        public final StatBlock rtfModel;
        public final StatBlock rtfEndToEnd;
        public final String modelId;
        public final String onnxDir;
        public final String language;
        public final String task;
        public final int maxNewTokens;
        public final Map<String, String> notes;

        private Summary(Map<String, Object> configUsed, int nFiles, StatBlock latencyModelOnlyS, StatBlock latencyEndToEndS,
                        Map<String, StatBlock> breakdownS, StatBlock rtfModel, StatBlock rtfEndToEnd,
                        String modelId, String onnxDir, String language, String task, int maxNewTokens,
                        Map<String, String> notes) {
            this.configUsed = configUsed;
            this.nFiles = nFiles;
            this.latencyModelOnlyS = latencyModelOnlyS;
            this.latencyEndToEndS = latencyEndToEndS;
            this.breakdownS = breakdownS;
            this.rtfModel = rtfModel;
            this.rtfEndToEnd = rtfEndToEnd;
            this.modelId = modelId;
            this.onnxDir = onnxDir;
            this.language = language;
            this.task = task;
            this.maxNewTokens = maxNewTokens;
            this.notes = notes;
        }

        static Summary build(Config cfg, Args args, int nFiles,
                             List<Double> modelOnly, List<Double> endToEnd,
                             List<Double> load, List<Double> preprocess, List<Double> decode,
                             List<Double> rtfModel, List<Double> rtfEndToEnd) {
            Map<String, StatBlock> breakdown = new HashMap<>();
            breakdown.put("load_s", StatBlock.of(load));
            breakdown.put("preprocess_s", StatBlock.of(preprocess));
            breakdown.put("decode_s", StatBlock.of(decode));

            Map<String, String> notes = new HashMap<>();
            notes.put("longform", "30s chunking with timestamp token heuristics and greedy decoding (decoder-with-past when available)");

            return new Summary(
                    cfg.asMap(),
                    nFiles,
                    StatBlock.of(modelOnly),
                    StatBlock.of(endToEnd),
                    breakdown,
                    StatBlock.of(rtfModel),
                    StatBlock.of(rtfEndToEnd),
                    args.modelId,
                    args.onnxDir,
                    args.language,
                    args.task,
                    args.maxNewTokens,
                    notes
            );
        }
    }

    private static class StatBlock {
        public final double min;
        public final double median;
        public final double p90;
        public final double p95;
        public final double max;
        public final double mean;

        private StatBlock(double min, double median, double p90, double p95, double max, double mean) {
            this.min = round(min, 6);
            this.median = round(median, 6);
            this.p90 = round(p90, 6);
            this.p95 = round(p95, 6);
            this.max = round(max, 6);
            this.mean = round(mean, 6);
        }

        static StatBlock of(List<Double> values) {
            if (values.isEmpty()) {
                return new StatBlock(Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN);
            }
            List<Double> sorted = new ArrayList<>(values);
            sorted.sort(Comparator.naturalOrder());
            double min = sorted.get(0);
            double max = sorted.get(sorted.size() - 1);
            double median = percentile(sorted, 50);
            double p90 = percentile(sorted, 90);
            double p95 = percentile(sorted, 95);
            double mean = mean(values);
            return new StatBlock(min, median, p90, p95, max, mean);
        }

        private static double percentile(List<Double> sorted, double p) {
            int n = sorted.size();
            if (n == 1) {
                return sorted.get(0);
            }
            double k = (n - 1) * (p / 100.0);
            int f = (int) Math.floor(k);
            int c = (int) Math.ceil(k);
            if (f == c) {
                return sorted.get(f);
            }
            return sorted.get(f) + (sorted.get(c) - sorted.get(f)) * (k - f);
        }

        private static double mean(List<Double> values) {
            double sum = 0.0;
            for (double v : values) {
                sum += v;
            }
            return sum / values.size();
        }
    }
}
