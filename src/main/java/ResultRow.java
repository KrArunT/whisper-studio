public class ResultRow {
    public final String file;
    public final double durationS;
    public final double endToEndS;
    public final double rtf;
    public final String text;

    public ResultRow(String file, double durationS, double endToEndS, double rtf, String text) {
        this.file = file;
        this.durationS = durationS;
        this.endToEndS = endToEndS;
        this.rtf = rtf;
        this.text = text;
    }
}
