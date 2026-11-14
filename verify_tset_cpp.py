"""
Verifiser C++-kjernen mot T-settets panel-fasit (hits_truth_tset.txt,
eier-verifisert 2026-11-14). Andre oracle ved siden av verify_cset_cpp.py:
annen skiveflate (mangeringet 2-fargers), andre ringavstander, og tre kjente
vanskelige tilfeller.

Baseline 2026-11-14 (kjerne 1.1.0): T1/T3/T5/T7/T8 PASS, T2 avvist
(ringomraadet kuttet av framekanten), T4 7/63 mot detekterbart maal 8/73
(ett treff helt skjult i 10.x-klyngen - C3-klassens overlapp), T6 55 mot 54
(+1 poeng, presisjon).

Kravet er INGEN REGRESJON: bildene i REQUIRED skal bestaa (antall+sum mot
detekterbart maal). T2/T4/T6 rapporteres som straekkmaal - en forbedring der
er funn, ikke krav. Exit 1 kun hvis et REQUIRED-bilde feiler.

Kjoer:  .venv\\Scripts\\python.exe verify_tset_cpp.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

CLI = Path("core/build/bestefar_cli.exe")
IN = Path("Testsett")
TRUTH = Path("hits_truth_tset.txt")

# Detekterbart maal der det avviker fra panelsummen: T4 har ett HELT skjult
# 9.1-treff (eier 2026-11-14) -> 8 markoerer, sum 82-9=73.
DETECTABLE = {"T4": (8, 73)}
REQUIRED = {"T1", "T3", "T5", "T7", "T8"}


def load_truth(path):
    truth = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#")[0].strip()   # taal inline-kommentarer
        if not line:
            continue
        m = re.match(r"(T\d+)\s+(\d+)\s+(\d+)\s", line + " ")
        if not m:
            continue
        truth[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return truth


def main():
    if not CLI.exists():
        print(f"Mangler {CLI} - bygg foerst"); return 1
    truth = load_truth(TRUTH)
    n_req_fail = 0
    print(f"{'BILDE':6}{'STATUS':12}{'TREFF':10}{'SUM':10}{'KRAV':8}")
    for name in sorted(truth, key=lambda s: int(s[1:])):
        cnt, ssum = DETECTABLE.get(name, truth[name])
        proc = subprocess.run([str(CLI), str(IN / f"{name}.jpg")],
                              capture_output=True, text=True, timeout=600)
        try:
            out = json.loads(proc.stdout.strip())
        except json.JSONDecodeError:
            out = {"status": "JSONERR", "hits": [], "sum_integer": 0}
        req = "KRAV" if name in REQUIRED else "straekk"
        if out["status"] != "OK":
            ok = False
            print(f"{name:6}{'AVVIST':12}{'(' + str(cnt) + ')':10}{ssum:<10}{req:8}")
        else:
            got_c, got_s = len(out["hits"]), out["sum_integer"]
            ok = got_c == cnt and got_s == ssum
            print(f"{name:6}{'PASS' if ok else 'FAIL':12}"
                  f"{f'{got_c}/{cnt}':10}{f'{got_s}/{ssum}':10}{req:8}")
        if name in REQUIRED and not ok:
            n_req_fail += 1
    print(f"\nRegresjonskrav ({len(REQUIRED)} bilder): "
          f"{'OK' if n_req_fail == 0 else f'{n_req_fail} FEILET'}")
    return 1 if n_req_fail else 0


if __name__ == "__main__":
    sys.exit(main())
