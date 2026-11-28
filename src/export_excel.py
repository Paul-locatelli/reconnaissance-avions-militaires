"""Classeur Excel des résultats : chaque CSV de reports/ dans un onglet mis en forme.

Les CSV restent la référence (le code les relit). Mais un Excel réglé en français attend le
point-virgule comme séparateur et la virgule décimale : ouvert directement, un CSV y tient dans
une seule colonne. Ce classeur range chaque valeur dans sa colonne, avec des en-têtes lisibles.

Usage : python -m src.export_excel   (à relancer après compare_models ou un entraînement)
Sortie : reports/resultats.xlsx
"""
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.config import REPORTS_DIR

OUTPUT = REPORTS_DIR / "resultats.xlsx"
# (fichier, onglet) dans l'ordre de lecture : résultats d'abord, dataset ensuite
SHEETS = [
    ("comparaison_resume.csv", "Comparaison"),
    ("comparaison_test.csv", "Par classe"),
    ("cls_convnext_tiny_test.csv", "Classifieur ConvNeXt"),
    ("cls_resnet50_test.csv", "Classifieur ResNet50"),
    ("yolo11s_avion_test.csv", "Détecteur seul"),
    ("yolo11s_20cls_test.csv", "YOLO 20 classes (Ultralytics)"),
    ("class_stats.csv", "Dataset par classe"),
    ("split_summary.csv", "Découpage"),
]
HEADERS = {
    "Unnamed: 0": "Classe", "approche": "Approche", "classe": "Classe", "avions": "Avions",
    "precision": "Précision", "rappel": "Rappel", "f1": "F1", "AP50_95": "AP50-95",
    "seuil (val)": "Seuil (val)", "f1 (val)": "F1 (val)", "ms/image": "ms / image", "vignettes": "Vignettes",
    "images": "Images", "largeur_mediane_px": "Largeur médiane (px)", "hauteur_mediane_px": "Hauteur médiane (px)",
    "tronques": "Avions coupés au bord", "train_avions": "Train : avions", "train_images": "Train : images",
    "val_avions": "Val : avions", "val_images": "Val : images", "test_avions": "Test : avions",
    "test_images": "Test : images",
}
TOTAL_ROWS = {"global", "moyenne", "accuracy", "macro avg", "weighted avg"}
HEADER_FILL = PatternFill("solid", fgColor="DCE6F1")


def number_format(column: pd.Series) -> str | None:
    """Entiers sans décimale, scores entre 0 et 1 avec 3 décimales, le reste arrondi à l'unité."""
    if not pd.api.types.is_numeric_dtype(column):
        return None
    values = column.dropna()
    if (values == values.round()).all() or (values.abs() > 1).any():
        return "0"
    return "0.000"


def write_sheet(writer, df: pd.DataFrame, name: str) -> None:
    df.to_excel(writer, sheet_name=name, index=False)
    ws = writer.sheets[name]
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.font, cell.fill = Font(bold=True), HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for k, column in enumerate(df.columns, start=1):
        letter, fmt = get_column_letter(k), number_format(df[column])
        width = max(len(str(column)), *(len(str(v)) for v in df[column].head(200))) if len(df) else len(str(column))
        ws.column_dimensions[letter].width = min(max(width + 2, 9), 40)
        if fmt:
            for cell in ws[letter][1:]:
                cell.number_format = fmt
    if "Classe" in df.columns:   # lignes de total en gras
        for row, label in enumerate(df["Classe"], start=2):
            if str(label) in TOTAL_ROWS:
                for cell in ws[row]:
                    cell.font = Font(bold=True)


def main() -> None:
    with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
        for file, name in SHEETS:
            path = REPORTS_DIR / file
            if path.exists():
                write_sheet(writer, pd.read_csv(path).rename(columns=HEADERS), name)
                print(f"{name:32s} <- {file}")
    print("classeur :", OUTPUT)


if __name__ == "__main__":
    main()
