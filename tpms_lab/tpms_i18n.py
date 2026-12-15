"""TPMS Lab - Italian translation of the interface (Blender side)."""
import bpy

_IT = {
    # panel
    "Surface": "Superficie",
    "Mix with": "Mescola con",
    "Mix": "Mix",
    "Cells and size": "Celle e dimensione",
    "Cells": "Celle",
    "Cell size": "Dimensione cella",
    "Shape": "Forma",
    "Edge rounding": "Arrotondamento bordi",
    "Detail": "Dettaglio",
    "Refine": "Raffinamento",
    "Uniform wall": "Parete uniforme",
    "Ignore triangle cap": "Ignora limite triangoli",
    "Deform space": "Deformazione dello spazio",
    "Twist": "Torsione",
    "Taper": "Rastremazione",
    "Bend": "Curvatura",
    "Warp": "Distorsione",
    "Warp frequency": "Frequenza distorsione",
    "Warp seed": "Seme distorsione",
    "Genome (random harmonics)": "Genoma (armoniche casuali)",
    "Genome": "Genoma",
    "Genome seed": "Seme genoma",
    "Terms": "Termini",
    "Complexity": "Complessità",
    "Smoothing": "Levigatura",
    "Live update": "Aggiornamento in tempo reale",
    "Live quality": "Qualità in tempo reale",
    "Mode": "Modalità",
    "Thickness": "Spessore",
    "Level": "Livello",
    "Invert": "Inverti",
    # enums
    "Sheet": "Lamina",
    "Solid": "Solido",
    "Fast": "Veloce",
    "Normal": "Normale",
    "High": "Alta",
    "Box": "Cubo",
    "Sphere": "Sfera",
    "Cylinder": "Cilindro",
    "Schwarz D (Diamond)": "Schwarz D (Diamante)",
    # messages (panel)
    "%s triangles": "%s triangoli",
    "Capped to %s triangles": "Limitato a %s triangoli",
    "Detail %d, Refine %d": "Dettaglio %d, Raffinamento %d",
    "Detail lowered to protect memory": "Dettaglio ridotto per proteggere la memoria",
    "Reduced while editing; refined when you stop":
        "Ridotto durante la modifica; rifinito quando ci si ferma",
    # operators
    "Variant": "Variante",
    "Surprise": "Sorpresa",
    "Build at full detail": "Costruisci a dettaglio pieno",
    "Freeze": "Congela",
    # tooltips
    "Add a triply periodic minimal surface":
        "Aggiunge una superficie minima triplamente periodica",
    "New random genome (keeps the current surface type)":
        "Nuovo genoma casuale (mantiene il tipo di superficie)",
    "Random surface, mix, deformation and genome":
        "Superficie, mix, deformazione e genoma casuali",
    "Rebuild now at the chosen detail, ignoring the live limit":
        "Ricostruisce subito al dettaglio scelto, senza il limite del tempo reale",
    "Keep the mesh as it is and remove the live parameters":
        "Mantiene la mesh così com'è e rimuove i parametri",
    "Rebuild the mesh while changing parameters":
        "Ricostruisce la mesh mentre si cambiano i parametri",
    "Detail of the mesh while you change parameters. The full quality comes back by itself when you stop":
        "Dettaglio della mesh mentre si cambiano i parametri. La qualità piena torna da sola quando ci si ferma",
    "Coarse preview while you edit: about 35,000 grid samples, quick projection, no smoothing":
        "Anteprima grossolana durante la modifica: circa 35.000 campioni di griglia, proiezione rapida, nessuna levigatura",
    "Balanced preview (about 220,000 samples)":
        "Anteprima equilibrata (circa 220.000 campioni)",
    "Finer preview (about 550,000 samples): slower with many cells":
        "Anteprima più fine (circa 550.000 campioni): più lenta con molte celle",
    "Let Build at full detail and Freeze make meshes above the triangle cap (slow and heavy). The automatic pass when you stop editing stays capped":
        "Permette a Costruisci a dettaglio pieno e a Congela di superare il limite di triangoli (lento e pesante). Il passaggio automatico a riposo resta limitato",
    "Blend between the two surface fields":
        "Mescolanza tra i due campi di superficie",
    "Samples per cell: higher means finer triangles":
        "Campioni per cella: più alto significa triangoli più fini",
    "Adaptive detail: where the shape bends faster than the grid can follow, its cubes are split into 2 or 3 per side (1 = off). Applied when you stop editing and by Build at full detail":
        "Dettaglio adattivo: dove la forma si curva più rapidamente della griglia, i cubi vengono divisi in 2 o 3 per lato (1 = disattivato). Si applica quando ci si ferma e con Costruisci a dettaglio pieno",
    "Thin wall following the surface": "Parete sottile che segue la superficie",
    "Solid on one side of the surface": "Pieno da un lato della superficie",
    "Wall thickness in field units; thin walls need no extra Detail":
        "Spessore della parete, in unità del campo; le pareti sottili non richiedono Dettaglio extra",
    "Iso-level: shifts the surface": "Iso-livello: sposta la superficie",
    "Smooth random distortion of space": "Distorsione casuale e liscia dello spazio",
    "Amount of random harmonics mixed into the field":
        "Quantità di armoniche casuali mescolate al campo",
    "Highest harmonic: 1 gives smooth large forms, 3 finer detail":
        "Armonica massima: 1 dà forme ampie e lisce, 3 dettagli più fini",
    "Keep the wall the same thickness everywhere, also where the space is stretched (strong Warp, Genome)":
        "Mantiene lo stesso spessore ovunque, anche dove lo spazio è stirato (Distorsione e Genoma forti)",
    "Passes that even out the triangles without changing the shape":
        "Passaggi che uniformano i triangoli senza cambiare la forma",
    "Radius of the rounded cut edges, in mesh steps: low values give sharper edges, high values softer ones. A thin wall is never rounded beyond a half-round rim":
        "Raggio dei bordi di taglio arrotondati, in passi della mesh: valori bassi danno bordi più netti, valori alti più morbidi. Una parete sottile non viene mai arrotondata oltre un semicerchio",
}
_OPERATORS = ("Variant", "Surprise", "Build at full detail", "Freeze")

_TRANSLATIONS = {"it_IT": {("*", k): v for k, v in _IT.items()}}
# contesto proprio: Blender traduce già "Surface" (con un refuso: "Superfice")
_TRANSLATIONS["it_IT"][("TPMSLab", "Surface")] = _IT["Surface"]
for _k in _OPERATORS:
    _TRANSLATIONS["it_IT"][("Operator", _k)] = _IT[_k]


def register():
    bpy.app.translations.register(__name__, _TRANSLATIONS)


def unregister():
    bpy.app.translations.unregister(__name__)
