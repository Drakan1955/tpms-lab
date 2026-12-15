# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Drakan
"""Etichette del pannello mandate a capo secondo la larghezza della barra."""

import blf
import bpy


def _spezza(testo, larghezza, misura):
    righe, riga = [], ""
    for parola in testo.split():
        prova = parola if not riga else riga + " " + parola
        if riga and misura(prova) > larghezza:
            righe.append(riga)
            riga = parola
        else:
            riga = prova
    if riga:
        righe.append(riga)
    return righe or [""]


def scrivi(layout, testo, icon=None):
    """Etichetta a capo automatico. `testo` è già tradotto."""
    if icon == "NONE":
        icon = None
    prefs = bpy.context.preferences
    scala = prefs.system.ui_scale
    blf.size(0, prefs.ui_styles[0].widget.points * scala)
    region = bpy.context.region
    larghezza = region.width if region else 300 * scala
    disponibile = max(80 * scala, larghezza - (88 if icon else 62) * scala)
    righe = _spezza(testo, disponibile, lambda t: blf.dimensions(0, t)[0])
    col = layout.column(align=True)
    for i, riga in enumerate(righe):
        if icon:
            col.label(text=riga, translate=False, icon=icon if i == 0 else "BLANK1")
        else:
            col.label(text=riga, translate=False)
