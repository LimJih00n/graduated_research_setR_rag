#!/usr/bin/env python3
"""
Convert markdown report to PDF with Korean font support using fpdf2
Handles: horizontal rules (---), bold (**text**), math formulas ($$...$$)
"""

from fpdf import FPDF
from pathlib import Path
import re

class KoreanPDF(FPDF):
    def __init__(self):
        super().__init__()
        # Add Korean font (use Windows built-in Malgun Gothic)
        font_path = "C:/Windows/Fonts/malgun.ttf"
        bold_font_path = "C:/Windows/Fonts/malgunbd.ttf"
        if Path(font_path).exists():
            self.add_font("Malgun", "", font_path)
            if Path(bold_font_path).exists():
                self.add_font("Malgun", "B", bold_font_path)
            self.korean_font = "Malgun"
        else:
            self.korean_font = "Helvetica"
            print("Warning: Korean font not found, using Helvetica")

    def header(self):
        pass

    def footer(self):
        self.set_y(-15)
        self.set_font(self.korean_font, '', 9)
        self.cell(0, 10, f'- {self.page_no()} -', align='C')

    def draw_horizontal_line(self):
        """Draw a horizontal rule"""
        self.ln(3)
        y = self.get_y()
        self.set_line_width(0.3)
        self.set_draw_color(150, 150, 150)
        self.line(20, y, 190, y)
        self.ln(5)

    def write_mixed_text(self, text, font_name, base_size=11):
        """Write text with bold parts rendered properly"""
        # Split by bold markers
        parts = re.split(r'(\*\*[^*]+\*\*)', text)

        for part in parts:
            if part.startswith('**') and part.endswith('**'):
                # Bold text
                bold_text = part[2:-2]
                self.set_font(font_name, 'B', base_size)
                self.write(6, bold_text)
                self.set_font(font_name, '', base_size)
            else:
                # Normal text
                self.write(6, part)


def parse_markdown_to_pdf(md_path, pdf_path):
    """Parse markdown and generate PDF"""
    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()
        lines = content.split('\n')

    pdf = KoreanPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    font = pdf.korean_font

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()

        # Skip empty lines
        if not line.strip():
            pdf.ln(3)
            i += 1
            continue

        # Horizontal rule (---)
        if line.strip() == '---':
            pdf.draw_horizontal_line()
            i += 1
            continue

        # Title (# heading)
        if line.startswith('# ') and not line.startswith('## '):
            pdf.set_font(font, 'B', 18)
            text = line[2:].strip()
            pdf.ln(5)
            pdf.multi_cell(0, 10, text, align='C')
            pdf.ln(3)
            # Add underline
            pdf.set_line_width(0.5)
            pdf.set_draw_color(50, 50, 50)
            pdf.line(30, pdf.get_y(), 180, pdf.get_y())
            pdf.ln(5)
            i += 1
            continue

        # H2 (## heading)
        if line.startswith('## '):
            pdf.set_font(font, 'B', 14)
            text = line[3:].strip()
            pdf.ln(8)
            pdf.multi_cell(0, 8, text)
            pdf.ln(3)
            i += 1
            continue

        # H3 (### heading)
        if line.startswith('### '):
            pdf.set_font(font, 'B', 12)
            text = line[4:].strip()
            pdf.ln(5)
            pdf.multi_cell(0, 7, text)
            pdf.ln(2)
            i += 1
            continue

        # Math formula ($$...$$)
        if line.strip().startswith('$$'):
            # Collect math content
            math_content = line.strip()
            if not math_content.endswith('$$') or math_content == '$$':
                i += 1
                while i < len(lines) and '$$' not in lines[i]:
                    math_content += ' ' + lines[i].strip()
                    i += 1
                if i < len(lines):
                    math_content += ' ' + lines[i].strip()
                    i += 1
            else:
                i += 1

            # Clean up math formula for display
            math_content = math_content.replace('$$', '').strip()
            # Replace LaTeX commands with ASCII-safe text
            math_content = math_content.replace('\\text{', '').replace('}', ' ')
            math_content = math_content.replace('\\arg\\max', 'argmax')
            math_content = math_content.replace('\\max', 'max')
            math_content = math_content.replace('\\sum', 'SUM')
            math_content = math_content.replace('\\in', ' in ')
            math_content = math_content.replace('\\subseteq', ' subset ')
            math_content = math_content.replace('\\leq', ' <= ')
            math_content = math_content.replace('\\sim', 'sim')
            math_content = math_content.replace('_{', '_').replace('^{', '^')
            math_content = math_content.replace('|S|=k', '|S|=k')
            math_content = math_content.replace('|S|', '|S|')
            math_content = re.sub(r'\s+', ' ', math_content)  # Clean whitespace

            pdf.set_font(font, '', 10)
            pdf.set_fill_color(245, 245, 245)
            pdf.ln(3)
            # Center the formula
            pdf.set_x(30)
            pdf.multi_cell(150, 6, math_content, fill=True, align='C')
            pdf.ln(3)
            pdf.set_font(font, '', 11)
            continue

        # Image (![alt](path))
        img_match = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', line)
        if img_match:
            img_path = img_match.group(2)
            full_path = Path(md_path).parent / img_path
            if full_path.exists():
                pdf.ln(5)
                # Center image
                try:
                    pdf.image(str(full_path), x=25, w=160)
                except Exception as e:
                    pdf.set_font(font, '', 10)
                    pdf.cell(0, 6, f"[Image: {img_path}]", ln=True, align='C')
                pdf.ln(5)
            else:
                pdf.set_font(font, '', 10)
                pdf.set_text_color(128, 128, 128)
                pdf.cell(0, 6, f"[Image not found: {img_path}]", ln=True, align='C')
                pdf.set_text_color(0, 0, 0)
            i += 1
            continue

        # Table handling
        if '|' in line and line.strip().startswith('|'):
            # Collect all table rows
            table_rows = []
            while i < len(lines) and '|' in lines[i]:
                row = lines[i].strip()
                # Skip separator rows
                if not re.match(r'^\|[\s\-:|]+\|$', row):
                    cells = [c.strip() for c in row.split('|')[1:-1]]
                    if cells:
                        # Clean bold markers from cells
                        cells = [re.sub(r'\*\*([^*]+)\*\*', r'\1', c) for c in cells]
                        table_rows.append(cells)
                i += 1

            if table_rows:
                pdf.set_font(font, '', 9)
                pdf.ln(3)

                # Calculate column widths
                num_cols = len(table_rows[0])
                col_width = 170 / num_cols

                for row_idx, row in enumerate(table_rows):
                    for col_idx, cell in enumerate(row):
                        if row_idx == 0:
                            pdf.set_font(font, 'B', 9)
                            pdf.set_fill_color(230, 230, 230)
                            pdf.cell(col_width, 7, cell[:25], border=1, fill=True, align='C')
                        else:
                            pdf.set_font(font, '', 9)
                            pdf.cell(col_width, 7, cell[:25], border=1, align='C')
                    pdf.ln()
                pdf.ln(3)
            continue

        # Reference items [1], [2], etc.
        if re.match(r'^\[\d+\]', line.strip()):
            pdf.set_font(font, '', 10)
            text = line.strip()
            # Remove markdown formatting
            text = re.sub(r'\*([^*]+)\*', r'\1', text)
            pdf.multi_cell(0, 5, text)
            pdf.ln(1)
            i += 1
            continue

        # Regular paragraph with bold support
        pdf.set_font(font, '', 11)

        # Collect multi-line paragraph
        paragraph = line.strip()
        while (i + 1 < len(lines) and
               lines[i + 1].strip() and
               not lines[i + 1].startswith('#') and
               not lines[i + 1].startswith('|') and
               not lines[i + 1].strip().startswith('$$') and
               not lines[i + 1].strip() == '---' and
               not lines[i + 1].startswith('!') and
               not re.match(r'^\[\d+\]', lines[i + 1].strip())):
            i += 1
            paragraph += ' ' + lines[i].strip()

        # Handle inline code `text`
        paragraph = re.sub(r'`([^`]+)`', r'[\1]', paragraph)

        # Check if paragraph has bold text
        if '**' in paragraph:
            pdf.write_mixed_text(paragraph, font, 11)
            pdf.ln(8)
        else:
            pdf.multi_cell(0, 6, paragraph, align='J')
            pdf.ln(2)

        i += 1

    pdf.output(pdf_path)
    print(f"PDF saved: {pdf_path}")


if __name__ == "__main__":
    input_md = Path("record/기말보고서_20200071_임지훈_최종.md")
    output_pdf = Path("record/기말보고서_20200071_임지훈_최종.pdf")

    print(f"Converting {input_md} to PDF...")
    parse_markdown_to_pdf(input_md, output_pdf)
