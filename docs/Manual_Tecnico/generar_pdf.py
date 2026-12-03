# generar_pdf.py
# ============================================================================
# Convierte MANUAL_TECNICO.md en MANUAL_TECNICO.pdf con Pandoc + LaTeX.
#
#   python docs/Manual_Tecnico/generar_pdf.py
#
# Requisitos (solo para el PDF, no para ejecutar los modelos):
#   - Pandoc:  https://pandoc.org/installing.html
#   - LaTeX:   MiKTeX (Windows) o TeX Live (Linux/macOS)
#
# El Markdown tiene un indice escrito a mano y un titulo pensados para
# GitHub; aqui se reemplazan por la portada y el indice automaticos de LaTeX.
# ============================================================================

import os
import re
import subprocess
import tempfile

AQUI = os.path.dirname(os.path.abspath(__file__))
FUENTE = os.path.join(AQUI, "MANUAL_TECNICO.md")
SALIDA = os.path.join(AQUI, "MANUAL_TECNICO.pdf")

ENCABEZADO = r"""---
title: "Manual técnico"
subtitle: "Simulación de sistemas de Filippov: modelo SI 2D y modelo SIR 3D"
date: "Repositorio Sistemas\\_Filippov\\_Python · Diciembre de 2026"
lang: es-ES
documentclass: article
fontsize: 11pt
geometry: margin=2.2cm
colorlinks: true
toc-depth: 2
header-includes:
  - \usepackage{fvextra}
  - \RecustomVerbatimEnvironment{verbatim}{Verbatim}{breaklines,breakanywhere,fontsize=\footnotesize}
  - \DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,breakanywhere,commandchars=\\\{\},fontsize=\footnotesize}
  - \AtBeginDocument{\renewcommand{\labelitemi}{\textbullet}\renewcommand{\labelitemii}{\textendash}}
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

"""


def main():
    md = open(FUENTE, encoding="utf-8").read()
    # Se descarta el titulo y el indice manual: el cuerpo empieza en la seccion 1
    md = md[md.index("## 1. Cómo leer este manual"):]
    # Se sube un nivel cada titulo (## -> #) fuera de los bloques de codigo
    partes = re.split(r"(```.*?```)", md, flags=re.S)
    for k in range(0, len(partes), 2):           # indices pares: texto normal
        partes[k] = re.sub(r"(?m)^#(#+ )", r"\1", partes[k])
    md = ENCABEZADO + "".join(partes)

    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False,
                                     encoding="utf-8", dir=AQUI) as tmp:
        tmp.write(md)
    try:
        subprocess.run(["pandoc", tmp.name, "-o", SALIDA, "--toc",
                        "--pdf-engine=pdflatex", "--resource-path", AQUI],
                       check=True, cwd=AQUI)
    finally:
        os.remove(tmp.name)
    print(f"PDF generado: {SALIDA}")


if __name__ == "__main__":
    main()
