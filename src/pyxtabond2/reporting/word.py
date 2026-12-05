"""Word export of one estimation result (``PyXtabond2Results.to_word``), as in 0.0.4.

``python-docx`` is imported only when a document is written.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .latex import diagnostics_frame, results_frame, summary_as_text

__all__ = ["results_to_word"]


def results_to_word(
    res: Any, filepath: str = "xtabond2_results.docx", full_output: bool = False
) -> None:
    """Write ``res`` to a .docx file: the ``summary()`` text, or tables (see ``to_word``)."""
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Cm, Pt
    except ImportError:
        print("Error: The 'python-docx' module is required.")
        return

    doc = Document()
    if full_output:
        doc.add_heading(
            f"Estimation Results (Raw Output): {res.model_name.capitalize()} GMM", level=0
        )
        for section in doc.sections:
            section.left_margin = Cm(1.5)
            section.right_margin = Cm(1.5)
        p = doc.add_paragraph()
        run = p.add_run(summary_as_text(res))
        run.font.name = "Courier New"
        run.font.size = Pt(8)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    else:
        doc.add_heading(f"Estimation Results: {res.model_name.capitalize()} GMM", level=0)
        if res.model_name == "system GMM":
            n_obs = int(np.sum(res.engine.is_level))
        else:
            n_obs = res.engine.n_obs
        doc.add_paragraph(f"Dependent Variable: {res.dep_var}")
        doc.add_paragraph(f"Method: {res.step_name.title()}")
        doc.add_paragraph(f"Observations: {n_obs}")
        doc.add_paragraph(f"Number of groups: {res.engine.N_groups}")
        doc.add_paragraph(f"Number of instruments: {res.engine.n_instruments}")

        doc.add_heading("Coefficients", level=1)
        res_df = results_frame(res)
        table = doc.add_table(rows=1, cols=len(res_df.columns) + 1)
        table.style = "Table Grid"
        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = "Variable"
        for i, col_name in enumerate(res_df.columns):
            hdr_cells[i + 1].text = col_name
        for index, row in res_df.iterrows():
            row_cells = table.add_row().cells
            row_cells[0].text = str(index)
            for i, val in enumerate(row):
                row_cells[i + 1].text = f"{val:.4f}" if isinstance(val, int | float) else str(val)

        doc.add_heading("Diagnostic Tests", level=1)
        diag_df = diagnostics_frame(res)
        table_diag = doc.add_table(rows=1, cols=len(diag_df.columns))
        table_diag.style = "Table Grid"
        hdr_cells_diag = table_diag.rows[0].cells
        for i, col_name in enumerate(diag_df.columns):
            hdr_cells_diag[i].text = col_name
        for _, row in diag_df.iterrows():
            row_cells = table_diag.add_row().cells
            for i, val in enumerate(row):
                row_cells[i].text = str(val)

    doc.save(filepath)
    mode_str = "raw" if full_output else "academic"
    print(f"Word output ({mode_str}) successfully saved to: {filepath}")
