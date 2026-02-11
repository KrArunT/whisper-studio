import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import javax.sound.sampled.DataLine;
import javax.sound.sampled.SourceDataLine;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicReference;

final class AudioPlaybackController {
    interface Handle {
        void stop();
    }

    private AudioPlaybackController() {
    }

    static Handle play(Path path) throws Exception {
        return AudioPlayer.start(path);
    }

    static void stop(AtomicReference<Handle> audioRef) {
        Handle player = audioRef.getAndSet(null);
        if (player != null) {
            player.stop();
        }
    }

    private static PlaybackStream openPlaybackStream(Path path) throws Exception {
        PlaybackStream pcm = openPcmStream(path);
        if (isLineSupported(pcm.format)) {
            return pcm;
        }
        pcm.close();

        List<AudioFormat> fallbacks = List.of(
                new AudioFormat(AudioFormat.Encoding.PCM_SIGNED, 44100f, 16, 2, 4, 44100f, false),
                new AudioFormat(AudioFormat.Encoding.PCM_SIGNED, 44100f, 16, 1, 2, 44100f, false),
                new AudioFormat(AudioFormat.Encoding.PCM_SIGNED, 48000f, 16, 2, 4, 48000f, false),
                new AudioFormat(AudioFormat.Encoding.PCM_SIGNED, 48000f, 16, 1, 2, 48000f, false)
        );

        for (AudioFormat target : fallbacks) {
            PlaybackStream candidate = openPcmStream(path);
            try {
                if (AudioSystem.isConversionSupported(target, candidate.format) && isLineSupported(target)) {
                    AudioInputStream converted = AudioSystem.getAudioInputStream(target, candidate.stream);
                    return new PlaybackStream(converted, target);
                }
            } catch (Exception ignored) {
                // fall through
            } finally {
                if (!isLineSupported(target)) {
                    candidate.close();
                }
            }
            candidate.close();
        }
        throw new IllegalStateException("No supported audio line for playback.");
    }

    private static PlaybackStream openPcmStream(Path path) throws Exception {
        if (path == null || !Files.exists(path)) {
            throw new IllegalArgumentException("Audio file not found: " + path);
        }
        AudioInputStream input = AudioSystem.getAudioInputStream(path.toFile());
        AudioFormat baseFormat = input.getFormat();
        AudioFormat pcm = toPcmFormat(baseFormat);
        if (!baseFormat.matches(pcm)) {
            AudioInputStream converted = AudioSystem.getAudioInputStream(pcm, input);
            return new PlaybackStream(converted, pcm);
        }
        return new PlaybackStream(input, baseFormat);
    }

    private static AudioFormat toPcmFormat(AudioFormat baseFormat) {
        int channels = Math.max(1, baseFormat.getChannels());
        float sampleRate = baseFormat.getSampleRate();
        boolean bigEndian = baseFormat.isBigEndian();
        return new AudioFormat(
                AudioFormat.Encoding.PCM_SIGNED,
                sampleRate,
                16,
                channels,
                channels * 2,
                sampleRate,
                bigEndian
        );
    }

    private static boolean isLineSupported(AudioFormat format) {
        return AudioSystem.isLineSupported(new DataLine.Info(SourceDataLine.class, format));
    }

    private static Handle tryStartExternalPlayer(Path path) {
        List<List<String>> commands = externalPlayerCommands(path);
        for (List<String> cmd : commands) {
            try {
                Process process = new ProcessBuilder(cmd).start();
                return new ExternalProcessAudioPlayer(process);
            } catch (IOException ignored) {
                // try next command
            }
        }
        return null;
    }

    private static List<List<String>> externalPlayerCommands(Path path) {
        String file = path.toAbsolutePath().toString();
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        List<List<String>> commands = new ArrayList<>();
        if (os.contains("mac")) {
            commands.add(List.of("afplay", file));
            commands.add(List.of("ffplay", "-nodisp", "-autoexit", "-loglevel", "error", file));
            return commands;
        }
        if (os.contains("win")) {
            String psPath = file.replace("'", "''");
            commands.add(List.of("powershell", "-NoProfile", "-Command",
                    "(New-Object Media.SoundPlayer '" + psPath + "').PlaySync();"));
            return commands;
        }
        commands.add(List.of("ffplay", "-nodisp", "-autoexit", "-loglevel", "error", file));
        commands.add(List.of("mpv", "--no-video", "--really-quiet", file));
        commands.add(List.of("cvlc", "--play-and-exit", "--quiet", file));
        commands.add(List.of("paplay", file));
        commands.add(List.of("aplay", file));
        return commands;
    }

    private static class PlaybackStream implements AutoCloseable {
        final AudioInputStream stream;
        final AudioFormat format;

        PlaybackStream(AudioInputStream stream, AudioFormat format) {
            this.stream = stream;
            this.format = format;
        }

        @Override
        public void close() {
            try {
                stream.close();
            } catch (IOException ignored) {
                // ignore close errors
            }
        }
    }

    private abstract static class AudioPlayer implements Handle {
        static Handle start(Path path) throws Exception {
            try {
                return JavaAudioPlayer.start(path);
            } catch (Exception javaErr) {
                Handle external = tryStartExternalPlayer(path);
                if (external != null) {
                    return external;
                }
                throw new IllegalStateException(
                        "No supported audio output found. Install one of: ffplay, mpv, cvlc, paplay, aplay.",
                        javaErr
                );
            }
        }
    }

    private static class JavaAudioPlayer extends AudioPlayer {
        private final AudioInputStream stream;
        private final SourceDataLine line;
        private final Thread thread;
        private volatile boolean stop;

        private JavaAudioPlayer(AudioInputStream stream, SourceDataLine line) {
            this.stream = stream;
            this.line = line;
            this.thread = new Thread(this::playLoop, "audio-player");
            this.thread.setDaemon(true);
        }

        static JavaAudioPlayer start(Path path) throws Exception {
            PlaybackStream playback = openPlaybackStream(path);
            DataLine.Info info = new DataLine.Info(SourceDataLine.class, playback.format);
            SourceDataLine line = (SourceDataLine) AudioSystem.getLine(info);
            line.open(playback.format);
            line.start();
            JavaAudioPlayer player = new JavaAudioPlayer(playback.stream, line);
            player.thread.start();
            return player;
        }

        @Override
        public void stop() {
            stop = true;
            try {
                line.stop();
            } catch (Exception ignored) {
                // ignore
            }
            try {
                line.close();
            } catch (Exception ignored) {
                // ignore
            }
            try {
                stream.close();
            } catch (IOException ignored) {
                // ignore
            }
        }

        private void playLoop() {
            byte[] buffer = new byte[4096];
            try {
                int read;
                while (!stop && (read = stream.read(buffer)) != -1) {
                    if (read > 0) {
                        line.write(buffer, 0, read);
                    }
                }
                line.drain();
            } catch (Exception ignored) {
                // ignore playback errors
            } finally {
                stop();
            }
        }
    }

    private static class ExternalProcessAudioPlayer extends AudioPlayer {
        private final Process process;

        private ExternalProcessAudioPlayer(Process process) {
            this.process = process;
        }

        @Override
        public void stop() {
            process.destroy();
            try {
                process.waitFor();
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
            if (process.isAlive()) {
                process.destroyForcibly();
            }
        }
    }
}
