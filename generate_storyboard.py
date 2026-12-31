#!/usr/bin/env python3
"""
Generate a six-frame-per-page A4 portrait storyboard PDF.

Expected project structure:
    Storyboard_Project/
        images/
            123.jpg
            123_v2.jpg
            123a.jpg
        storyboard_data.csv
        generate_storyboard.py
        output/

CSV columns (case-insensitive):
    Filename, Description, Dialogue

The Filename value should identify the storyboard frame, e.g. 123 or 123a.
Image extensions supported: jpg, jpeg, png, tif, tiff, bmp, gif, webp.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif", ".webp"}

# Examples recognised:
#   123.jpg       -> frame 123, version 1
#   123a.jpg      -> frame 123a, version 1
#   123_v2.jpg    -> frame 123, version 2
#   123a_v3.jpg   -> frame 123a, version 3
#
# The optional letter suffix is part of the frame identifier. The optional
# _vN suffix is the revision number and is not part of the frame identifier.
FILENAME_RE = re.compile(
    r"^(?P<number>\d+)(?P<suffix>[a-z]*)(?:_v(?P<version>\d+))?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Frame:
    number: int
    suffix: str
    version: int
    path: Path

    @property
    def sort_key(self):
        return (self.number, self.suffix.lower())


def parse_image_name(path: Path) -> Optional[Frame]:
    """Parse a supported storyboard image filename."""
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return None

    if "ignore" in path.stem.lower():
        return None

    match = FILENAME_RE.fullmatch(path.stem)
    if not match:
        return None

    return Frame(
        number=int(match.group("number")),
        suffix=(match.group("suffix") or "").lower(),
        version=int(match.group("version") or 1),
        path=path,
    )


def find_latest_images(images_dir: Path) -> list[Frame]:
    """Return one image per frame identifier, keeping the highest version."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Image folder does not exist: {images_dir}")
    if not images_dir.is_dir():
        raise NotADirectoryError(f"Not a folder: {images_dir}")

    latest: dict[tuple[int, str], Frame] = {}
    ignored_count = 0
    unmatched: list[str] = []

    for path in images_dir.iterdir():
        if not path.is_file():
            continue
        if "ignore" in path.stem.lower():
            ignored_count += 1
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        frame = parse_image_name(path)
        if frame is None:
            unmatched.append(path.name)
            continue

        key = frame.sort_key
        current = latest.get(key)

        # If versions tie, prefer the explicit versioned filename, then use
        # a stable case-insensitive filename tie-breaker.
        if current is None or (
            frame.version,
            "_v" in frame.path.stem.lower(),
            frame.path.name.lower(),
        ) > (
            current.version,
            "_v" in current.path.stem.lower(),
            current.path.name.lower(),
        ):
            latest[key] = frame

    frames = sorted(latest.values(), key=lambda item: item.sort_key)

    print(f"Found {len(frames)} storyboard frames.")
    if ignored_count:
        print(f"Skipped {ignored_count} filename(s) containing 'ignore'.")
    if unmatched:
        print("Skipped filenames that did not match the naming convention:")
        for name in unmatched:
            print(f"  - {name}")

    return frames


def normalise_frame_id(value: str) -> Optional[tuple[int, str]]:
    """Convert a CSV identifier such as '123a' or '123a_v2' to a frame key."""
    value = Path(str(value).strip()).stem
    match = FILENAME_RE.fullmatch(value)
    if not match:
        return None
    return int(match.group("number")), (match.group("suffix") or "").lower()


def load_csv_data(csv_path: Path) -> dict[tuple[int, str], dict[str, str]]:
    """Load descriptions and dialogue indexed by frame identifier."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames:
            raise ValueError("The CSV is empty or has no header row.")

        # Accept common variations in column headings.
        columns = {name.strip().lower(): name for name in reader.fieldnames if name}
        filename_col = next(
            (columns[name] for name in ("filename", "frame", "frame number", "image", "image name")
             if name in columns),
            None,
        )
        description_col = next(
            (columns[name] for name in ("description", "shot description", "visual")
             if name in columns),
            None,
        )
        dialogue_col = next(
            (columns[name] for name in ("dialogue", "dialog", "important dialogue")
             if name in columns),
            None,
        )

        if filename_col is None:
            raise ValueError(
                "CSV needs a 'Filename' column. Expected headings include "
                "'Filename', 'Description' and 'Dialogue'."
            )

        data: dict[tuple[int, str], dict[str, str]] = {}
        for row_number, row in enumerate(reader, start=2):
            raw_id = (row.get(filename_col) or "").strip()
            if not raw_id:
                continue

            key = normalise_frame_id(raw_id)
            if key is None:
                print(f"Warning: CSV row {row_number}: unrecognised frame ID {raw_id!r}.")
                continue

            data[key] = {
                "description": (row.get(description_col) or "").strip() if description_col else "",
                "dialogue": (row.get(dialogue_col) or "").strip() if dialogue_col else "",
            }

    return data


def safe_text(value: str) -> str:
    """Escape text for ReportLab Paragraph markup and preserve line breaks."""
    from xml.sax.saxutils import escape
    return escape(value).replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br/>")


def draw_fitted_paragraph(
    pdf: canvas.Canvas,
    text: str,
    x: float,
    top_y: float,
    width: float,
    max_height: float,
    *,
    font_name: str = "Helvetica",
    font_size: float = 7.2,
    min_font_size: float = 5.8,
    leading: Optional[float] = None,
    color=colors.HexColor("#252525"),
) -> float:
    """
    Draw text inside a fixed area. Reduce font size if needed; if still too
    long, trim at a word boundary and add an ellipsis. Returns used height.
    """
    if not text:
        return 0

    current_size = font_size
    while current_size >= min_font_size:
        style = ParagraphStyle(
            name="panel_text",
            fontName=font_name,
            fontSize=current_size,
            leading=leading or current_size * 1.22,
            textColor=color,
            alignment=TA_LEFT,
            spaceAfter=0,
            spaceBefore=0,
            allowWidows=0,
            allowOrphans=0,
        )
        paragraph = Paragraph(safe_text(text), style)
        _, height = paragraph.wrap(width, max_height)
        if height <= max_height:
            paragraph.drawOn(pdf, x, top_y - height)
            return height
        current_size -= 0.25

    # At the minimum font size, shorten the text so the panel remains tidy.
    words = text.split()
    low, high = 0, len(words)
    best = "…"
    style = ParagraphStyle(
        name="panel_text_trimmed",
        fontName=font_name,
        fontSize=min_font_size,
        leading=min_font_size * 1.2,
        textColor=color,
        alignment=TA_LEFT,
        spaceAfter=0,
        spaceBefore=0,
    )
    while low <= high:
        mid = (low + high) // 2
        candidate = " ".join(words[:mid]).rstrip(" ,;:") + "…"
        paragraph = Paragraph(safe_text(candidate), style)
        _, height = paragraph.wrap(width, max_height)
        if height <= max_height:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1

    paragraph = Paragraph(safe_text(best), style)
    _, height = paragraph.wrap(width, max_height)
    paragraph.drawOn(pdf, x, top_y - height)
    return height


def draw_image_fit(
    pdf: canvas.Canvas,
    image_path: Path,
    x: float,
    y: float,
    box_width: float,
    box_height: float,
) -> None:
    """Draw an image proportionally inside a box, without cropping."""
    try:
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            image_width, image_height = image.size
    except Exception as exc:
        raise ValueError(f"Could not read image '{image_path}': {exc}") from exc

    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Image has invalid dimensions: {image_path}")

    scale = min(box_width / image_width, box_height / image_height)
    draw_width = image_width * scale
    draw_height = image_height * scale
    draw_x = x + (box_width - draw_width) / 2
    draw_y = y + (box_height - draw_height) / 2

    # ReportLab can read the common formats directly. Convert less-supported
    # formats (e.g. WebP, TIFF, GIF) to a temporary in-memory PNG.
    suffix = image_path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png"}:
        pdf.drawImage(
            str(image_path),
            draw_x,
            draw_y,
            width=draw_width,
            height=draw_height,
            preserveAspectRatio=True,
            mask="auto",
        )
    else:
        from io import BytesIO
        buffer = BytesIO()
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.save(buffer, format="PNG")
        buffer.seek(0)
        from reportlab.lib.utils import ImageReader
        pdf.drawImage(
            ImageReader(buffer),
            draw_x,
            draw_y,
            width=draw_width,
            height=draw_height,
            preserveAspectRatio=True,
        )


def draw_panel(
    pdf: canvas.Canvas,
    frame: Frame,
    metadata: dict[str, str],
    x: float,
    y: float,
    width: float,
    height: float,
) -> None:
    """Draw one storyboard panel."""
    pad = 3.0 * mm
    inner_x = x + pad
    inner_width = width - 2 * pad

    # Panel border and subtle frame-number strip.
    pdf.setStrokeColor(colors.HexColor("#AEB6BF"))
    pdf.setLineWidth(0.55)
    pdf.roundRect(x, y, width, height, 2 * mm, stroke=1, fill=0)

    header_h = 7.0 * mm
    pdf.setFillColor(colors.HexColor("#EEF1F4"))
    pdf.roundRect(
        x + 0.25 * mm,
        y + height - header_h - 0.25 * mm,
        width - 0.5 * mm,
        header_h,
        1.6 * mm,
        stroke=0,
        fill=1,
    )
    frame_label = f"{frame.number}{frame.suffix}"
    pdf.setFillColor(colors.HexColor("#17212B"))
    pdf.setFont("Helvetica-Bold", 8.5)
    pdf.drawString(inner_x, y + height - 5.0 * mm, frame_label)

    # Reserve a fixed image region. The image is fitted, never cropped.
    image_top = y + height - header_h - 2.0 * mm
    image_bottom = y + height - header_h - 49.0 * mm
    image_box_h = max(20 * mm, image_top - image_bottom)
    try:
        draw_image_fit(
            pdf,
            frame.path,
            inner_x,
            image_bottom,
            inner_width,
            image_box_h,
        )
    except Exception as exc:
        pdf.setFillColor(colors.HexColor("#B42318"))
        pdf.setFont("Helvetica", 7)
        pdf.drawCentredString(
            x + width / 2,
            image_bottom + image_box_h / 2,
            "IMAGE COULD NOT BE LOADED",
        )
        print(f"Warning: {exc}")

    # Divider below the image.
    text_top = image_bottom - 2.0 * mm
    pdf.setStrokeColor(colors.HexColor("#D7DCE1"))
    pdf.setLineWidth(0.4)
    pdf.line(inner_x, text_top, inner_x + inner_width, text_top)

    description = metadata.get("description", "")
    dialogue = metadata.get("dialogue", "")

    label_size = 6.1
    label_color = colors.HexColor("#59636E")
    content_bottom = y + 2.5 * mm
    available_text_h = max(10 * mm, text_top - content_bottom)

    # Allocate space between description and dialogue, giving dialogue a
    # little more room when it is present.
    if description and dialogue:
        desc_area = available_text_h * 0.55
        dialogue_area = available_text_h - desc_area
    elif description:
        desc_area = available_text_h
        dialogue_area = 0
    else:
        desc_area = 0
        dialogue_area = available_text_h

    cursor = text_top - 2.2 * mm

    if description:
        pdf.setFillColor(label_color)
        pdf.setFont("Helvetica-Bold", label_size)
        pdf.drawString(inner_x, cursor, "DESCRIPTION")
        cursor -= 1.5 * mm
        desc_height = max(0, desc_area - 4.0 * mm)
        used = draw_fitted_paragraph(
            pdf, description, inner_x, cursor, inner_width, desc_height,
            font_size=7.0,
        )
        cursor -= desc_area

    if dialogue:
        # A light background makes dialogue easy to distinguish.
        dialogue_top = cursor - 0.5 * mm
        dialogue_box_h = max(0, dialogue_area - 1.0 * mm)
        pdf.setFillColor(colors.HexColor("#F5F7F9"))
        pdf.roundRect(
            inner_x - 1.0 * mm,
            max(content_bottom, dialogue_top - dialogue_box_h),
            inner_width + 2.0 * mm,
            dialogue_box_h,
            1.2 * mm,
            stroke=0,
            fill=1,
        )
        pdf.setFillColor(label_color)
        pdf.setFont("Helvetica-Bold", label_size)
        pdf.drawString(inner_x, dialogue_top - 2.0 * mm, "DIALOGUE")
        draw_fitted_paragraph(
            pdf,
            dialogue,
            inner_x,
            dialogue_top - 3.0 * mm,
            inner_width,
            max(0, dialogue_box_h - 4.5 * mm),
            font_size=7.0,
            color=colors.HexColor("#202830"),
        )


def generate_pdf(
    frames: list[Frame],
    csv_data: dict[tuple[int, str], dict[str, str]],
    output_path: Path,
    project_title: str = "Storyboard",
) -> None:
    """Create an A4 portrait PDF with six panels per page."""
    if not frames:
        raise ValueError("No valid storyboard images were found.")

    page_width, page_height = A4
    margin_x = 10 * mm
    margin_top = 17 * mm
    margin_bottom = 12 * mm
    gutter_x = 5 * mm
    gutter_y = 4 * mm

    columns = 2
    rows = 3
    panel_width = (page_width - 2 * margin_x - gutter_x) / columns
    panel_height = (
        page_height - margin_top - margin_bottom - 2 * gutter_y
    ) / rows

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(output_path), pagesize=A4)
    pdf.setTitle(f"{project_title} - Storyboard")
    pdf.setAuthor("Storyboard PDF Generator")

    total_pages = (len(frames) + 5) // 6

    for page_index in range(total_pages):
        # Header
        pdf.setFillColor(colors.HexColor("#17212B"))
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(margin_x, page_height - 10 * mm, project_title)

        pdf.setStrokeColor(colors.HexColor("#17212B"))
        pdf.setLineWidth(0.8)
        pdf.line(
            margin_x,
            page_height - 13 * mm,
            page_width - margin_x,
            page_height - 13 * mm,
        )

        page_frames = frames[page_index * 6:(page_index + 1) * 6]

        for local_index, frame in enumerate(page_frames):
            row = local_index // columns
            col = local_index % columns

            x = margin_x + col * (panel_width + gutter_x)
            y = (
                page_height - margin_top
                - (row + 1) * panel_height
                - row * gutter_y
            )

            metadata = csv_data.get(
                frame.sort_key,
                {"description": "", "dialogue": ""},
            )
            draw_panel(pdf, frame, metadata, x, y, panel_width, panel_height)

        # Footer
        pdf.setFillColor(colors.HexColor("#68737D"))
        pdf.setFont("Helvetica", 7)
        pdf.drawRightString(
            page_width - margin_x,
            6 * mm,
            f"Page {page_index + 1} of {total_pages}",
        )
        pdf.showPage()

    pdf.save()
    print(f"PDF created: {output_path.resolve()}")


def title_from_project_name(project_name: str) -> str:
    """Convert underscore-separated project names into readable titles."""

    return " ".join(
        word.capitalize()
        for word in project_name.split("_")
        if word
    )

def discover_projects(root_dir: Path):
    print(f"\nSearching directory: {root_dir.resolve()}")
    print("\nFiles and folders Python can see:")

    for item in root_dir.iterdir():
        print(f"  {repr(item.name)}")

    projects = []
    image_suffix = "_storyboard_imgs"

    for images_dir in root_dir.iterdir():
        if not images_dir.is_dir():
            continue

        if not images_dir.name.endswith(image_suffix):
            continue

        project_name = images_dir.name[:-len(image_suffix)]

        csv_path = root_dir / f"{project_name}_storyboard_data.csv"

        print(f"\nPotential project: {project_name}")
        print(f"  Image folder exists: {images_dir.is_dir()}")
        print(f"  CSV path: {csv_path}")
        print(f"  CSV exists: {csv_path.is_file()}")

        if not csv_path.is_file():
            continue

        projects.append((project_name, images_dir, csv_path))

    return sorted(projects, key=lambda project: project[0].lower())

def main() -> int:

    parser = argparse.ArgumentParser(
        description="Generate storyboard PDFs for multiple film projects."
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Folder containing storyboard project folders and CSV files."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Folder where generated PDFs will be saved."
    )

    args = parser.parse_args()

    root_dir = args.root.resolve()

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else root_dir / "output"
    )

    if not root_dir.is_dir():
        print(f"ERROR: Project folder not found: {root_dir}")
        return 1

    # Find all available projects.
    projects = discover_projects(root_dir)

    if not projects:
        print("No matching storyboard projects found.")
        return 1

    print(f"Found {len(projects)} storyboard projects.")

    output_dir.mkdir(parents=True, exist_ok=True)

    successful = 0
    failed = 0

    # Process each project independently.
    for project_name, images_dir, csv_path in projects:

        print(f"\nProcessing project: {project_name}")

        # Create a readable film title.
        display_title = title_from_project_name(project_name)

        # Create the output PDF filename.
        output_path = (
            output_dir / f"{project_name}_storyboard.pdf"
        )

        try:

            # Find and sort the latest image versions.
            frames = find_latest_images(images_dir)

            if not frames:
                print("No valid images found. Skipping project.")
                failed += 1
                continue

            # Load the matching CSV.
            csv_data = load_csv_data(csv_path)

            # Generate the PDF.
            generate_pdf(
                frames,
                csv_data,
                output_path,
                display_title
            )

            # Report any missing CSV information.
            missing = [
                frame for frame in frames
                if frame.sort_key not in csv_data
            ]

            if missing:
                print(
                    f"WARNING: {len(missing)} images "
                    "have no matching CSV entry."
                )

            successful += 1

        except Exception as exc:

            print(f"ERROR processing {display_title}: {exc}")
            failed += 1

    print("\n--------------------------------")
    print("STORYBOARD GENERATION COMPLETE")
    print("--------------------------------")

    print(f"Successful projects: {successful}")
    print(f"Failed projects: {failed}")
    print(f"Output folder: {output_dir}")

    return 0 if successful > 0 and failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
