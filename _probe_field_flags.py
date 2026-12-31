"""
Re-evaluering av belysningsflaggene mot EKTE feltfoto (AAP-K1, issue #17).

`core/ARCHITECTURE.md` "Belysningsflaggene 2026-11-14" konkluderte med at de
tre flaggene beholdes default AV, og at de kunne re-evalueres billig naar ekte
feltfoto fantes:

    "matrisen er syntetisk, og ekte feltfoto fra testmodusen (issue #17) kan
     re-evaluere dem billig via CLI-miljoevariablene"

Dette er det scriptet. Soesterscriptet er `_probe_robustness_cpp.py`
(syntetiske perturbasjoner av C-settet); de to maaler ulike ting og erstatter
ikke hverandre.

METODEN ER IKKE DEN SAMME SOM I NOVEMBER, og det er med vilje. 23 av 34
feltbilder gir mer enn ett svar under +-1 LSB pikselstoey - mindre enn
forskjellen mellom to JPEG-dekodere (maalt 2026-12-31, AAP-K1). Ett CLI-kall
per bilde per flagg ville derfor maalt stoey og ikke flagg. Hver celle kjoeres
isteden R ganger: én uforstyrret + (R-1) med +-1 LSB stoey, med SAMME
stoeytrekninger for alle flagg, og rapporteres som "hvor mange av R traff
fasiten". Et flagg maa flytte den broeken for aa telle.

`SUM kun stabile` er den linja som betyr noe. Et flagg maalt paa et bilde som
uansett gir fire ulike svar, er ikke maalt.

Krever `Felttest/2026-12-29/` (bilder + fasit.txt). Den katalogen er bevisst
IKKE i repoet (.gitignore, commit dbbc7e1) - akkurat som `Testsett/`, som
`_probe_robustness_cpp.py` krever.

Kjoer:  .venv\\Scripts\\python.exe _probe_field_flags.py [R]
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

CLI = Path("core/build/bestefar_cli.exe")
IMGD = Path("Felttest/2026-12-29/bilder")
# Fasiten ligger i repoet, bildene ikke — samme deling som hits_truth.txt
# (C-settet) og hits_truth_tset.txt (T-settet).
TRUTH = Path("hits_truth_felt.txt")

# Flaggene fra core/cli/main.cpp. Kun CLI leser dem; biblioteket og appen
# bruker alltid config.h-defaults.
CONFIGS = [
    ("baseline", {}),
    ("detrend15", {"BF_RING_DETREND": "15"}),
    ("peakpct99", {"BF_RING_PEAKPCT": "99"}),
    ("stretch", {"BF_RING_STRETCH": "1"}),
]

# Maalt stabile under +-1 LSB stoey (2026-12-31). Resten gir flere svar paa
# samme bilde og kan ikke baere en flaggsammenligning.
STABLE = {
    "bestefar_20261229_134339", "bestefar_20261229_134508",
    "bestefar_20261229_135916", "bestefar_20261229_140003",
    "bestefar_20261229_142716", "bestefar_20261229_143749",
    "bestefar_20261229_143824", "bestefar_20261229_144402",
    "bestefar_20261229_144419",
}


def load_truth(path):
    truth = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"(\S+)\s+(\d+)\s+(\d+)\s+(.*)", line)
        if m:
            truth[m.group(1)] = dict(count=int(m.group(2)), sum=int(m.group(3)))
    return truth


def run(path, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    p = subprocess.run([str(CLI), str(path)], capture_output=True, text=True,
                       timeout=600, env=env)
    try:
        return json.loads(p.stdout.strip())
    except json.JSONDecodeError:
        return None


def scored_ok(out, want):
    """Tom skive (0/0) er riktig baade som avvisning og som 0 treff."""
    if out is None:
        return False
    if want["count"] == 0:
        return out["status"] != "OK" or len(out["hits"]) == 0
    return (out["status"] == "OK" and len(out["hits"]) == want["count"]
            and out["sum_integer"] == want["sum"])


def main():
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    if not CLI.exists():
        print("Mangler", CLI)
        return 1
    if not TRUTH.exists():
        print("Mangler", TRUTH, "- Felttest/ er ikke i repoet, se docstring")
        return 1
    truth = load_truth(TRUTH)
    names = sorted(truth)
    tmp = Path(tempfile.mkdtemp(prefix="bf_field_"))
    print("# Belysningsflagg mot feltfoto 2026-12-29, R=%d kjoeringer per celle" % R)
    print("# temp:", tmp)
    print()

    # Forbered R varianter per bilde ÉN gang: alle flagg maa se de samme
    # pikslene, ellers sammenlignes ulike stoeytrekninger mot hverandre.
    variants, missing = {}, []
    for name in names:
        # Filnavnet baerer appens verdikt som suffiks (..._3treff_sum21.jpg).
        # Fasiten navngir bildet med tidsstempelet alene - den stabile
        # identiteten - saa slaa opp paa prefiks.
        cand = sorted(IMGD.glob(name + "*.jpg"))
        if not cand:
            missing.append(name)
            continue
        img = cv2.imread(str(cand[0]), cv2.IMREAD_COLOR)
        rng = np.random.default_rng(20261229)
        paths = []
        for k in range(R):
            p = tmp / ("%s_%d.png" % (name, k))
            if k == 0:
                cv2.imwrite(str(p), img)
            else:
                n = rng.integers(-1, 2, img.shape, dtype=np.int16)
                cv2.imwrite(str(p), np.clip(img.astype(np.int16) + n, 0, 255)
                            .astype(np.uint8))
            paths.append(p)
        variants[name] = paths

    # En tabell uten rader er ikke et resultat. Stopp framfor aa skrive "0/0"
    # i alle kolonner, som ser ut som "ingen forskjell mellom flaggene".
    if missing:
        print("STOPP: fant ikke bilde for %d av %d fasitlinjer:"
              % (len(missing), len(names)))
        for m in missing:
            print("   ", m)
        return 2

    cw = 12
    print("bilde".ljust(30) + "".join(c[:cw].ljust(cw) for c, _ in CONFIGS)
          + "  fasit    stabil")
    print("-" * 104)
    tot = {c: 0 for c, _ in CONFIGS}
    tot_stable = {c: 0 for c, _ in CONFIGS}
    n_cells = n_cells_stable = 0
    for name in names:
        want = truth[name]
        row = []
        for cname, env in CONFIGS:
            hits = sum(scored_ok(run(p, env), want) for p in variants[name])
            tot[cname] += hits
            if name in STABLE:
                tot_stable[cname] += hits
            row.append("%d/%d" % (hits, R))
        n_cells += R
        if name in STABLE:
            n_cells_stable += R
        print(name[9:].ljust(30) + "".join(c.ljust(cw) for c in row)
              + ("  %d/%-6d %s" % (want["count"], want["sum"],
                                   "ja" if name in STABLE else "nei")))
    print("-" * 104)
    print("SUM alle".ljust(30)
          + "".join(("%d/%d" % (tot[c], n_cells)).ljust(cw) for c, _ in CONFIGS))
    print("SUM kun stabile".ljust(30)
          + "".join(("%d/%d" % (tot_stable[c], n_cells_stable)).ljust(cw)
                    for c, _ in CONFIGS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
