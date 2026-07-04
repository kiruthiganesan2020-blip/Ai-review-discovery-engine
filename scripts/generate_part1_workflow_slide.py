from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "part1_review_analysis_workflow.pdf"
PAGE = landscape((13.333 * inch, 7.5 * inch))

GREEN = colors.HexColor("#1DB954")
INK = colors.HexColor("#172018")
MUTED = colors.HexColor("#59635B")
LINE = colors.HexColor("#D8DED7")
PANEL = colors.HexColor("#F7F8F5")
TEAL = colors.HexColor("#047D78")
CORAL = colors.HexColor("#C54F3F")
GOLD = colors.HexColor("#A66F00")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(OUT), pagesize=PAGE)
    w, h = PAGE

    c.setFillColor(colors.white)
    c.rect(0, 0, w, h, fill=1, stroke=0)

    c.setFillColor(GREEN)
    c.circle(0.6 * inch, h - 0.6 * inch, 0.2 * inch, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(0.92 * inch, h - 0.67 * inch, "Spotify Growth PM Case - Part 1")

    c.setFillColor(MUTED)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(0.75 * inch, h - 1.35 * inch, "AI-POWERED REVIEW DISCOVERY ENGINE")

    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 34)
    c.drawString(0.75 * inch, h - 1.82 * inch, "Collection -> Google Gemini AI Processing -> Synthesis")

    c.setFillColor(MUTED)
    c.setFont("Helvetica", 14)
    c.drawString(0.75 * inch, h - 2.17 * inch, "Analyze App Store, Play Store, Reddit, community forum, and social media feedback before proposing any product solution.")

    steps = [
        ("1", "Collection", "App Store, Play Store, Reddit, forums, and social media CSV/JSON/JSONL."),
        ("2", "Schema", "Normalize source, ID, text, rating, author, timestamp, and metadata."),
        ("3", "Gemini AI", "Extract theme, sentiment, feature, user segment, and representative quote."),
        ("4", "Cluster/RAG", "Group repeated patterns and keep records ready for analyst Q&A."),
        ("5", "Synthesis", "Theme dashboard, segment matrix, frequency ranking, and discovery question answers."),
    ]

    box_w = 2.32 * inch
    x0 = 0.75 * inch
    y = 2.25 * inch
    gap = 0.18 * inch
    colors_for_steps = [GREEN, TEAL, GOLD, CORAL, GREEN]

    for idx, (num, title, desc) in enumerate(steps):
        x = x0 + idx * (box_w + gap)
        c.setFillColor(PANEL)
        c.roundRect(x, y, box_w, 2.25 * inch, 8, fill=1, stroke=0)
        c.setStrokeColor(LINE)
        c.roundRect(x, y, box_w, 2.25 * inch, 8, fill=0, stroke=1)
        c.setFillColor(colors_for_steps[idx])
        c.circle(x + 0.35 * inch, y + 1.82 * inch, 0.16 * inch, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 11)
        c.drawCentredString(x + 0.35 * inch, y + 1.78 * inch, num)
        c.setFillColor(INK)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(x + 0.25 * inch, y + 1.35 * inch, title)
        c.setFillColor(MUTED)
        c.setFont("Helvetica", 10.5)
        text = c.beginText(x + 0.25 * inch, y + 1.05 * inch)
        text.setLeading(14)
        words = desc.split()
        line = ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if c.stringWidth(candidate, "Helvetica", 10.5) > box_w - 0.5 * inch:
                text.textLine(line)
                line = word
            else:
                line = candidate
        if line:
            text.textLine(line)
        c.drawText(text)

    c.setFillColor(INK)
    c.roundRect(0.75 * inch, 0.68 * inch, 11.85 * inch, 0.68 * inch, 8, fill=0, stroke=1)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(1.0 * inch, 0.95 * inch, "Test link:")
    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(1.75 * inch, 0.95 * inch, "http://127.0.0.1:8080/app/workflow.html")
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 11)
    c.drawString(5.35 * inch, 0.95 * inch, "Sample upload: /data/sample_feedback.csv")

    c.showPage()
    c.save()
    print(OUT)


if __name__ == "__main__":
    main()
