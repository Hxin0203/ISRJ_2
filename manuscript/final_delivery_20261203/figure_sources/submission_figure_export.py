"""Render-time alignment and PDF geometry checks for scientific figure exports."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.durable_io import atomic_json

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=ROOT/'outputs/submission_critical_20261128/figure_qa_scripts'


def export(fig,prefix):
    prefix=Path(prefix)
    sys.path.insert(0,str(SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=prefix.with_suffix('.alignment.json'),
                                       tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    for ext in ('png','pdf','svg'):
        fig.savefig(prefix.with_suffix('.'+ext),dpi=600)
    checks={}
    for label,command in (
        ('pdf_text',[sys.executable,str(SCRIPTS/'audit_pdf_text.py'),str(prefix.with_suffix('.pdf')),'--min-pt','5','--json']),
        ('pdf_collisions',[sys.executable,str(SCRIPTS/'audit_figure_collisions.py'),str(prefix.with_suffix('.pdf')),
                           '--json-out',str(prefix.with_suffix('.collision.json')),'--json'])):
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace')
        checks[label]={'exit_code':result.returncode,'output':result.stdout[-16000:],'stderr':result.stderr[-2000:]}
    atomic_json(prefix.with_suffix('.qa.json'),{'checks':checks,'visual_inspection':'PENDING','backend':'Python/Matplotlib'})
