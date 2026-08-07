from io import BytesIO

import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib import colors


def generate_evaluation_report(results, dataset_name, target_column):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("CKD Prediction Evaluation Report", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Dataset: {dataset_name}", styles["Heading2"]))
    story.append(Paragraph(f"Target Column: {target_column}", styles["BodyText"]))
    story.append(Spacer(1, 12))

    data = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
    for item in results:
        metrics = item["metrics"]
        data.append(
            [
                item["model_name"],
                metrics["accuracy"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
                metrics["roc_auc"],
            ]
        )

    table = Table(data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f77b4")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(table)
    doc.build(story)
    buffer.seek(0)
    return buffer
