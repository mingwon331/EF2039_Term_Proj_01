"""Gradio app: upload a chart image, get its table from DePlot, checked value by value by the CV path.

    python app.py      (serves http://127.0.0.1:7860; no browser window is opened)

The page shows the overlay (what the CV path read, drawn on the chart; flagged values are
red x marks labelled with the value DePlot gave), the table (series, x label, DePlot
value, CV value, difference as % of the calibrated y range, flagged, reasons, the flag
rule's score) and the table as a CSV download. The examples are the sample charts of data/samples, val_0092
first: DePlot reads its "1.5" as 150, which lies outside the calibrated axis range.

The models load on the first request and run on half the CPU cores at below-normal
priority (chart_digitizer/runtime.py).
"""

import tempfile
from pathlib import Path

from chart_digitizer.digitize import (
    TABLE_COLUMNS, ChartDigitizer, flag_markers, overlay_image, status_notes, table_rows, write_table_csv)

REPO_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = REPO_ROOT / "data" / "samples"
DEMO_CHART = "val_0092"
OVERLAY_SCALE = 2.0
INTRODUCTION = """# Chart digitizer
Upload a bar or line chart. **DePlot** (an image-to-table model) reads its table; the **CV path**
(plot area, OCR of the tick labels, axis calibration, bars or lines by color) reads the same chart on
its own, and the two are compared value by value. The comparison lists **reasons** to doubt a value:
the two differ by more than 2% of the axis range, DePlot's value lies outside the axis range, only one
of them found it, DePlot's output was cut off or unreadable, or the axis calibration is weak. A decision
tree trained on these checks gives every value a **score** (higher means more suspect;
not a probability); a value is **flagged** when its score reaches the threshold chosen on validation charts,
or when it has **duplicate_label_mismatch** (below).
Compare **ai_label** (DePlot) with **ocr_label** (the matched x-axis tick). A repeated AI label
paired with different tick text gets **duplicate_label_mismatch**, even if the values agree.
An empty label means that path supplied no text. **x_label** is the unique row key.

Overlay: dashed blue = plot area, green = y ticks used for the calibration, black = what the CV path
read, **red x = flagged value** (labelled with DePlot's value)."""


def example_paths(samples_dir=SAMPLES_DIR):
    """The sample chart images, the demo chart val_0092 first."""
    return sorted(Path(samples_dir).glob("*.png"), key=lambda path: (path.stem != DEMO_CHART, path.name))


def summarize(rows, notes=()):
    """'N values, M flagged', the reasons that occur and what went wrong, for the line above the table."""
    flagged = [row for row in rows if row["flagged"]]
    reasons = sorted({reason for row in flagged for reason in row["reasons"].split(", ") if reason})
    text = f"{len(rows)} values, {len(flagged)} flagged" + (f" (reasons: {', '.join(reasons)})." if reasons else ".")
    return text + "".join(f"\n\n**Note:** {note}." for note in notes)


def analyze(digitizer, image):
    """Read one chart: (overlay image, table as a DataFrame, CSV path, summary)."""
    import pandas as pd

    result = digitizer.digitize(image)
    rows = table_rows(result.checked)
    markers = flag_markers(result.checked, result.cv_reading.to_dict())
    overlay = overlay_image(result.rgb, result.cv_reading, markers, scale=OVERLAY_SCALE)
    csv_path = Path(tempfile.mkdtemp(prefix="chart_table_")) / "table.csv"
    write_table_csv(rows, csv_path)
    summary = summarize(rows, status_notes(result))
    return overlay, pd.DataFrame(rows, columns=list(TABLE_COLUMNS)), str(csv_path), summary


def review_rows(full_table):
    """Select rows for review from a completed analysis, keeping the original row order."""
    flagged = full_table.loc[full_table["flagged"].eq(True)]
    if full_table.empty:
        return flagged, "No values were extracted."
    if flagged.empty:
        return flagged, "No values were flagged for review."
    return flagged, f"Showing {len(flagged)} of {len(full_table)} values."


def build_app(digitizer):
    """The Gradio Blocks page around one ChartDigitizer."""
    import gradio as gr

    def read_chart(image_path):
        if image_path is None:
            raise gr.Error("Upload a chart image or pick an example first.")
        overlay, full_table, csv_path, summary = analyze(digitizer, image_path)
        return overlay, full_table, csv_path, summary, review_rows(full_table)

    def switch_view(flagged_only):
        return gr.Column(visible=not flagged_only), gr.Column(visible=flagged_only)

    # analytics_enabled=False: Gradio would otherwise report usage and check its version online.
    with gr.Blocks(title="Chart digitizer", analytics_enabled=False) as page:
        gr.Markdown(INTRODUCTION)
        with gr.Row():
            # image_mode=None: Gradio passes the uploaded file as it is (it would convert an RGBA chart
            # to RGB, its transparent parts black); load_rgb puts transparent parts on white.
            image = gr.Image(type="filepath", label="Chart image", image_mode=None)
            overlay = gr.Image(label="Overlay (flagged values in red)", interactive=False)
        button = gr.Button("Read chart", variant="primary")
        summary = gr.Markdown()
        flagged_only = gr.Checkbox(label="Show flagged values only", value=False)
        with gr.Column() as full_view:
            table = gr.Dataframe(headers=list(TABLE_COLUMNS), label="Values", interactive=False, wrap=True)
        with gr.Column(visible=False) as review_view:
            review_note = gr.Markdown()
            flagged_table = gr.Dataframe(headers=list(TABLE_COLUMNS), label="Flagged values", interactive=False, wrap=True)
        csv_file = gr.File(label="Download full table (CSV)", interactive=False)
        gr.Examples(examples=[[str(path)] for path in example_paths()], inputs=[image],
                    label=f"Examples from data/samples ({DEMO_CHART} first)")
        # State is per session. The public analyze endpoint still returns its four original outputs.
        review_result = gr.State()
        read = button.click(read_chart, inputs=[image], outputs=[overlay, table, csv_file, summary, review_result],
                            api_name="analyze")
        read.success(lambda result: result, inputs=review_result, outputs=[flagged_table, review_note],
                     api_visibility="private", show_progress="hidden")
        # Switching views only changes visibility. Both tables come from the same model run.
        flagged_only.change(switch_view, inputs=flagged_only, outputs=[full_view, review_view],
                            api_visibility="private", queue=False, show_progress="hidden")
    return page


def main():
    """Serve the app on 127.0.0.1:7860 without opening a browser."""
    from chart_digitizer.runtime import limit_cpu_usage

    limit_cpu_usage()
    build_app(ChartDigitizer()).launch(inbrowser=False, server_name="127.0.0.1", allowed_paths=[str(SAMPLES_DIR)])


if __name__ == "__main__":
    main()
