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
from datetime import datetime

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
                "dialogue": (row.get(dialogue_col) or "") if dialogue_col else "",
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


def make_paragraph(text, font_size=7.0, color=colors.HexColor("#252525")):
    """Create a ReportLab paragraph while preserving line breaks."""

    style = ParagraphStyle(
        name="storyboard_text",
        fontName="Helvetica",
        fontSize=font_size,
        leading=font_size * 1.22,
        textColor=color,
        alignment=TA_LEFT,
        spaceAfter=0,
        spaceBefore=0,
    )

    return Paragraph(safe_text(text), style)


def measure_panel_height(metadata, inner_width, minimum_height):
    """Calculate the full panel height, including all text and padding."""

    description = metadata.get("description", "")
    dialogue = metadata.get("dialogue", "")

    description_height = 0
    dialogue_height = 0

    # Measure description.
    if description:
        paragraph = make_paragraph(description, 7.0)
        _, description_height = paragraph.wrap(inner_width, 10000)

    # Measure dialogue using the same width as draw_panel().
    if dialogue:
        paragraph = make_paragraph(
            dialogue,
            7.0,
            colors.HexColor("#202830")
        )
        _, dialogue_height = paragraph.wrap(
            inner_width - 2 * mm,
            10000
        )

    # Space required below the image.
    text_space = 2 * mm  # Divider spacing

    if description:
        text_space += (
            5.7 * mm
            + description_height
        )

    if dialogue:
        text_space += (
            2.5 * mm       # Gap above dialogue box
            + 10.5 * mm     # Dialogue label and box padding
            + dialogue_height
        )

    # Space from panel top to bottom of image area.
    fixed_height = 56 * mm

    required_height = fixed_height + text_space

    return max(minimum_height, required_height)

def draw_panel(
    pdf: canvas.Canvas,
    frame: Frame,
    metadata: dict[str, str],
    x: float,
    y: float,
    width: float,
    height: float,
) -> None:
    """Draw one storyboard panel, allowing its text area to grow."""

    pad = 3.0 * mm
    inner_x = x + pad
    inner_width = width - 2 * pad

    # Panel border.
    pdf.setStrokeColor(colors.HexColor("#555555"))
    pdf.setLineWidth(0.55)
    pdf.roundRect(x, y, width, height, 2 * mm, stroke=1, fill=0)

    # Header strip.
    header_h = 7.0 * mm

    pdf.setFillColor(colors.HexColor("#EEEEEE"))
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
    pdf.drawString(
        inner_x,
        y + height - 5.0 * mm,
        frame_label
    )

    # Fixed-size image area, fitted without cropping.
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

    # Divider below image.
    text_top = image_bottom - 2.0 * mm

    pdf.setStrokeColor(colors.HexColor("#F8F8F8"))
    pdf.setLineWidth(0.4)
    pdf.line(
        inner_x,
        text_top,
        inner_x + inner_width,
        text_top
    )

    description = metadata.get("description", "")
    dialogue = metadata.get("dialogue", "")

    label_color = colors.HexColor("#59636E")
    cursor = text_top - 2.2 * mm

    # Description.
    if description:
        pdf.setFillColor(label_color)
        pdf.setFont("Helvetica-Bold", 6.1)
        pdf.drawString(inner_x, cursor, "DESCRIPTION")

        cursor -= 1.5 * mm

        paragraph = make_paragraph(description, 7.0)
        _, paragraph_height = paragraph.wrap(inner_width, 10000)

        paragraph.drawOn(
            pdf,
            inner_x,
            cursor - paragraph_height
        )

        cursor -= paragraph_height + 2 * mm

    # Dialogue, with a background that grows to fit all the text.
    # Dialogue, with label and text inside a growing grey box.
    if dialogue:

        # Add extra separation after the description.
        cursor -= 2.5 * mm

        paragraph = make_paragraph(
            dialogue,
            7.0,
            colors.HexColor("#202830")
        )

        _, paragraph_height = paragraph.wrap(inner_width - 2 * mm, 10000)

        # Calculate the complete dialogue box height.
        label_height = 3.0 * mm
        top_padding = 2.0 * mm
        bottom_padding = 2.0 * mm

        box_height = (
            top_padding
            + label_height
            + 1.5 * mm
            + paragraph_height
            + bottom_padding
        )

        box_top = cursor
        box_bottom = box_top - box_height

        # Draw grey background first.
        pdf.setFillColor(colors.HexColor("#F8F8F8"))
        pdf.roundRect(
            inner_x - 1.0 * mm,
            box_bottom,
            inner_width + 2.0 * mm,
            box_height,
            1.2 * mm,
            stroke=0,
            fill=1,
        )

        # Dialogue heading inside the grey box.
        pdf.setFillColor(label_color)
        pdf.setFont("Helvetica-Bold", 6.1)
        pdf.drawString(
            inner_x,
            box_top - top_padding - 2.0 * mm,
            "DIALOGUE"
        )

        # Dialogue text beneath the heading.
        paragraph.drawOn(
            pdf,
            inner_x + 1.0 * mm,
            box_bottom + bottom_padding
        )


def generate_pdf(
    frames: list[Frame],
    csv_data: dict[tuple[int, str], dict[str, str]],
    output_path: Path,
    project_title: str = "Storyboard",
) -> None:
    """Create an A4 portrait PDF with dynamically sized storyboard rows."""

    if not frames:
        raise ValueError("No valid storyboard images were found.")

    page_width, page_height = A4

    margin_x = 10 * mm
    margin_top = 17 * mm
    margin_bottom = 12 * mm

    gutter_x = 5 * mm
    gutter_y = 4 * mm

    columns = 2

    panel_width = (
        page_width - 2 * margin_x - gutter_x
    ) / columns

    usable_height = page_height - margin_top - margin_bottom

    # This is the normal height for each of three rows.
    minimum_panel_height = (
        usable_height - 2 * gutter_y
    ) / 3

    inner_width = panel_width - 6 * mm

    # Pair frames into rows and calculate the height each row needs.
    rows = []

    for index in range(0, len(frames), 2):
        row_frames = frames[index:index + 2]

        row_metadata = [
            csv_data.get(
                frame.sort_key,
                {"description": "", "dialogue": ""}
            )
            for frame in row_frames
        ]

        row_height = max(
            measure_panel_height(
                metadata,
                inner_width,
                minimum_panel_height
            )
            for metadata in row_metadata
        )

        if row_height > usable_height:
            raise ValueError(
                f"Storyboard row beginning with frame "
                f"{row_frames[0].number}{row_frames[0].suffix} "
                "is too tall to fit on one page. "
                "Consider shortening its text."
            )

        rows.append((row_frames, row_metadata, row_height))

    # Divide rows across pages without splitting a row.
    pages = []
    current_page = []
    remaining_height = usable_height

    for row in rows:
        row_height = row[2]

        required_height = row_height

        if current_page:
            required_height += gutter_y

        if required_height > remaining_height:
            pages.append(current_page)
            current_page = []
            remaining_height = usable_height

        if current_page:
            remaining_height -= gutter_y

        current_page.append(row)
        remaining_height -= row_height

    if current_page:
        pages.append(current_page)

    # Create PDF.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pdf = canvas.Canvas(str(output_path), pagesize=A4)

    pdf.setTitle(f"{project_title} - Storyboard")
    pdf.setAuthor("Storyboard PDF Generator")

    total_pages = len(pages)

    for page_index, page_rows in enumerate(pages):

        # Page header.
        pdf.setFillColor(colors.HexColor("#17212B"))
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(
            margin_x,
            page_height - 10 * mm,
            f"{project_title} - Storyboard"
        )

        pdf.setStrokeColor(colors.HexColor("#17212B"))
        pdf.setLineWidth(0.8)
        pdf.line(
            margin_x,
            page_height - 13 * mm,
            page_width - margin_x,
            page_height - 13 * mm,
        )

        # Start at the top of the storyboard area.
        current_top = page_height - margin_top

        for row_frames, row_metadata, row_height in page_rows:

            row_y = current_top - row_height

            # Draw the two panels in this row.
            for col, (frame, metadata) in enumerate(
                zip(row_frames, row_metadata)
            ):
                x = margin_x + col * (panel_width + gutter_x)

                draw_panel(
                    pdf,
                    frame,
                    metadata,
                    x,
                    row_y,
                    panel_width,
                    row_height,
                )

            current_top = row_y - gutter_y

        # Page footer.
        pdf.setFillColor(colors.HexColor("#8D8D8D"))
        pdf.setFont("Helvetica", 7)
        copyright_text = f"© {datetime.now().year} Dead Tree Films Ltd"
        pdf.drawString(
            margin_x,
            6 * mm,
            copyright_text
        )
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
