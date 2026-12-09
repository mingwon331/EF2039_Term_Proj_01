"""Command line: read a chart image with both paths and write the cross-checked table as CSV.

    python -m chart_digitizer.cli chart.png --out table.csv [--overlay overlay.png]

One row per value: series, x label, DePlot value, CV value, difference (% of the
calibrated y range), flagged, the reasons and the flag rule's score (see
chart_digitizer/digitize.py); what went wrong, if anything, is printed, and the exit code
is 1 when neither path read a value. The models run on half the CPU cores at below-normal
priority.
"""

import argparse
import sys

from chart_digitizer.digitize import (
    ChartDigitizer, flag_markers, overlay_image, status_notes, table_rows, write_table_csv)


def parse_arguments(argv=None):
    """Read the command-line options."""
    parser = argparse.ArgumentParser(prog="python -m chart_digitizer.cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", help="chart image (PNG or JPEG)")
    parser.add_argument("--out", required=True, help="CSV file to write")
    parser.add_argument("--overlay", default=None, help="also save the overlay image (PNG)")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (default: half the cores)")
    return parser.parse_args(argv)


def printable_stdout():
    """Print characters the output's encoding lacks as '?' instead of failing.

    Redirected output on Korean Windows is encoded as cp949, which has no emoji and few
    symbols; a chart label with one of them would otherwise stop the program after the work.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")


def main(argv=None, digitizer=None):
    """Read the chart, write the table (and the overlay) and print a short summary."""
    arguments = parse_arguments(argv)
    printable_stdout()
    if digitizer is None:
        from chart_digitizer.runtime import limit_cpu_usage

        limit_cpu_usage(arguments.threads)
        digitizer = ChartDigitizer()

    result = digitizer.digitize(arguments.image)
    rows = table_rows(result.checked)
    write_table_csv(rows, arguments.out)
    if arguments.overlay:
        from PIL import Image

        markers = flag_markers(result.checked, result.cv_reading.to_dict())
        Image.fromarray(overlay_image(result.rgb, result.cv_reading, markers, scale=2.0)).save(arguments.overlay)

    flagged = sum(row["flagged"] for row in rows)
    print(f"{len(rows)} values, {flagged} flagged; wrote {arguments.out}")
    for note in status_notes(result):
        print(f"  note: {note}")
    for row in rows:
        if row["flagged"]:
            score = "" if row["score"] is None else f"score {row['score']:.2f}"
            evidence = "; ".join(part for part in (row["reasons"], score) if part)
            print(f"  flagged: {row['series']} / {row['x_label']}: DePlot {row['deplot_value']}, "
                  f"CV {row['cv_value']} ({evidence})")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
