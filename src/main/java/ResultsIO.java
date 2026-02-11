import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

final class ResultsIO {
    private ResultsIO() {
    }

    static void writeCsv(String path, List<ResultRow> rows) throws IOException {
        try (PrintWriter writer = new PrintWriter(new BufferedWriter(
                new OutputStreamWriter(Files.newOutputStream(Paths.get(path)), StandardCharsets.UTF_8)))) {
            writer.println("file,duration_s,end_to_end_s,rtf,text");
            for (ResultRow row : rows) {
                writer.println(
                        csv(row.file) + "," +
                                csv(row.durationS) + "," +
                                csv(row.endToEndS) + "," +
                                csv(row.rtf) + "," +
                                csv(row.text)
                );
            }
        }
    }

    static void writeJson(ObjectMapper mapper, String path, Object value) throws IOException {
        mapper.writerWithDefaultPrettyPrinter().writeValue(Paths.get(path).toFile(), value);
    }

    static Map<String, String> loadCompareMap(ObjectMapper mapper, Path jsonPath) throws IOException {
        if (!Files.exists(jsonPath)) {
            return Collections.emptyMap();
        }
        JsonNode root = mapper.readTree(jsonPath.toFile());
        if (!root.isArray()) {
            return Collections.emptyMap();
        }
        Map<String, String> map = new HashMap<>();
        for (JsonNode node : root) {
            String file = node.path("file").asText("");
            String text = node.path("text").asText("");
            if (!file.isEmpty()) {
                map.put(file, text);
            }
        }
        return map;
    }

    static Map<String, ResultRow> loadResultRows(ObjectMapper mapper, Path jsonPath) throws IOException {
        if (!Files.exists(jsonPath)) {
            return Collections.emptyMap();
        }
        JsonNode root = mapper.readTree(jsonPath.toFile());
        if (!root.isArray()) {
            return Collections.emptyMap();
        }
        Map<String, ResultRow> map = new LinkedHashMap<>();
        for (JsonNode node : root) {
            String file = node.path("file").asText("");
            if (file.isEmpty()) {
                continue;
            }
            double duration = node.path("duration_s").asDouble(0.0);
            double endToEnd = node.path("end_to_end_s").asDouble(0.0);
            double rtf = node.path("rtf").asDouble(0.0);
            String text = node.path("text").asText("");
            map.put(file, new ResultRow(file, duration, endToEnd, rtf, text));
        }
        return map;
    }

    private static String csv(Object value) {
        String s = String.valueOf(value);
        if (s.contains(",") || s.contains("\"") || s.contains("\n") || s.contains("\r")) {
            s = s.replace("\"", "\"\"");
            return "\"" + s + "\"";
        }
        return s;
    }
}
