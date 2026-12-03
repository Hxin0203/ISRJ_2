"""Figure inventory for the 256-epoch edition. See REBUILD.md for commands."""
PLATES = {
    "Fig1": "draw_protocol.py",
    "Fig2": "draw_architecture.py",
    "Fig3, FigS1–S2": "draw_typical_scenes.py",
    "Fig4–8, FigS3–S6": "draw_registered_grids.py",
    "FigS7": "draw_stage_distribution.py",
}
if __name__ == "__main__":
    for figures, script in PLATES.items():
        print(f"{figures}: {script}")
