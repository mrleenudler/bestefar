"""
Stadielokalisering under +-1 LSB stoey (AAP-K8, issue #32).

Spoersmaalet: HVILKET stadium i analysekjeden gir foerst et DISKRET sprang naar
bildet forstyrres med +-1 LSB - til forskjell fra kontinuerlig drift i noen
desimaler? Uten det vet vi at svaret svinger, ikke hva som svinger.

METODE. Per bilde kjoeres R varianter: én uforstyrret (k=0) og R-1 med stoey.
Stoeymodellen er den samme som _probe_field_flags.py allerede bruker, og den er
riktig: PNG (tapsfritt), rng.integers(-1, 2) = uniform {-1,0,+1} per piksel per
kanal, fast seed, og baseline = samme bilde re-lagret som PNG. IKKE JPEG - da
maaler man rekomprimering og ikke +-1 LSB.

Kjernen kjoeres med BF_DEBUG_STAGES/OUTER/RINGS/HITS, som er ren stderr-logging
bak debug-flagg. Analysen er IKKE endret (eiers sperre 2027-01-02: maal og
rapporter foerst).

Hvert felt klassifiseres som DISKRET (antall, aksept/avvisning) eller
KONTINUERLIG (float). Et stadium har "slaatt om" naar et DISKRET felt har mer
enn én verdi over de R kjoeringene. Kontinuerlig drift rapporteres som spredning
og teller ikke som omslag - det er forskjellen punktet handler om.

Kjoer:  .venv\\Scripts\\python.exe _probe_lsb_stages.py [R] [filter]
  R       antall kjoeringer per bilde (default 6)
  filter  delstreng som velger bilder (default: alle feltbildene)
"""
import os
import re
import subprocess
import time
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

CLI = Path("core/build/bestefar_cli.exe")
IMGD = Path("Felttest/2026-12-29/bilder")
SEED = 20261229

# Stadiestigen i rekkefoelge. (navn, regex, [(feltnavn, diskret?)])
# Diskret = antall/aksept-avvisning. Kontinuerlig = float som alltid drifter litt.
LADDER = [
    ("skjerm", r"STAGE skjerm: (\S+)", [("funnet", True)]),
    ("ramme", r"STAGE ramme: (\d+)x(\d+)", [("w", True), ("h", True)]),
    ("extract1", r"EXTRACT: n_nonzero=(\d+) thr=([\d.]+) n_foer_subsample=(\d+)",
     [("n_nonzero", True), ("thr", False), ("n_pts", True)]),
    ("outer1", r"OUTER: n1=(\d+) c0=\(([-\d.]+),([-\d.]+)\) aksepterte=(\d+)",
     [("n1", True), ("c0x", False), ("c0y", False), ("n_band", True)]),
    ("outer2", r"OUTER2: n2=(\d+) c1=\(([-\d.]+),([-\d.]+)\) r_final=([\d.]+)",
     [("n2", True), ("c1x", False), ("c1y", False), ("r_final", False)]),
    ("outer", r"STAGE outer: c=\(([-\d.]+),([-\d.]+)\) r=([\d.]+)",
     [("cx", False), ("cy", False), ("r", False)]),
    ("calib1", r"STAGE calib1: delta=([\d.]+) R10=([-\d.]+) n=(\d+) "
               r"senter=\(([-\d.]+),([-\d.]+)\) port=(\S+)",
     [("delta", False), ("R10", False), ("n_harm", True),
      ("cx", False), ("cy", False), ("port", True)]),
    ("rekal", r"STAGE rekal: (\S+)", [("utfall", True)]),
    ("kandidater", r"HITS kandidater: (\d+)", [("n", True)]),
    ("dedup", r"HITS enhetlig\+dedup: (\d+)", [("n", True)]),
    ("treff", r"STAGE treff: n=(\d+) stoeyavvist=(\d)", [("n", True), ("avvist", True)]),
]
# Tellinger som maa samles opp (flere linjer per kjoering)
COUNTED = [("overlapp", r"HITS overlapp:"), ("sentrum", r"HITS sentrum:")]


def parse(stderr):
    """stderr -> {(stadium, felt): verdi}. Foerste forekomst vinner:
    calib1 og rekal har begge RINGS-blokker, og vi vil ha stadiet, ikke iterasjonen."""
    rec = {}
    for stage, rx, fields in LADDER:
        m = re.search(rx, stderr)
        if not m:
            continue
        for i, (fname, _) in enumerate(fields):
            rec[(stage, fname)] = m.group(i + 1)
    for stage, rx in COUNTED:
        rec[(stage, "n")] = str(len(re.findall(rx, stderr)))
    return rec


DISCRETE = {(s, f): d for s, _, fl in LADDER for f, d in fl}
DISCRETE.update({(s, "n"): True for s, _ in COUNTED})

# Ikke alt som er et heltall er et STRUKTURELT omslag. Bildebredden og
# populasjonstellingene er avrundinger av kontinuerlige stoerrelser: de endrer
# seg alltid litt under stoey, og aa kalle dem "omslag" drukner signalet.
# STRUKTURELLE felt er de der en annen verdi betyr en annen TOLKNING av bildet:
# antall aksepterte ringbaand, antall harmoniske, port-utfall, treffantall.
POPULATION = {("ramme", "w"), ("ramme", "h"),
              ("extract1", "n_nonzero"), ("extract1", "n_pts"),
              ("outer1", "n1"), ("outer2", "n2")}


def partition(vals):
    """Grupperingen av kjoeringsindekser, uavhengig av etikettene."""
    groups = {}
    for i, v in enumerate(vals):
        groups.setdefault(v, []).append(i)
    return sorted(tuple(g) for g in groups.values())


def informative(answer_part, R):
    """Har "deler likt som svaret" i det hele tatt kraft paa dette bildet?

    Gir bildet R ULIKE svar, er svarpartisjonen R energrupper - og da matcher
    ETHVERT felt med R ulike verdier, som nesten alle kontinuerlige felt har
    under stoey. Det er en degenerert match og ikke et funn. Testen krever at
    minst én svargruppe har mer enn én kjoering, saa det finnes noe aa forklare.
    """
    return len(answer_part) > 1 and any(len(g) > 1 for g in answer_part)


def aligned_continuous(fl, answer_part):
    """Skiller en kontinuerlig stoerrelse svargruppene reelt, eller overlapper de?
    Krav: stoerste spredning INNEN en gruppe < halve minste avstand MELLOM dem."""
    if len(answer_part) < 2:
        return False
    means, widths = [], []
    for grp in answer_part:
        vs = [fl[i] for i in grp]
        means.append(sum(vs) / len(vs))
        widths.append(max(vs) - min(vs))
    means.sort()
    gaps = [means[i + 1] - means[i] for i in range(len(means) - 1)]
    return min(gaps) > 2.0 * max(max(widths), 1e-12)


# Tidsgrense per kjoering. En tidsgrense er IKKE en maalefeil her - den er et
# utfall: at +-1 LSB kan ta analysen fra sekunder til minutter er like mye en
# manglende reproduserbarhet som en annen sum. Den telles derfor som et eget
# svar og stopper ikke serien. (Maalt 2027-01-02: 124949 brukte >600 s paa én
# stoeyvariant mens naboen brukte ~2 s.)
RUN_TIMEOUT = 180


def run_one(path):
    env = dict(os.environ)
    env.update(BF_DEBUG_STAGES="1", BF_DEBUG_OUTER="1",
               BF_DEBUG_RINGS="1", BF_DEBUG_HITS="1")
    t0 = time.time()
    try:
        p = subprocess.run([str(CLI), str(path)], capture_output=True, text=True,
                           timeout=RUN_TIMEOUT, env=env, errors="replace")
    except subprocess.TimeoutExpired:
        return {("meta", "sek"): "%.1f" % (time.time() - t0)}, "__TIMEOUT__"
    rec = parse(p.stderr)
    # Kjoeretid per kjoering. En stoeyvariant som tar to stoerrelsesordener
    # lengre enn naboen er like mye manglende reproduserbarhet som et annet
    # svar - og paa telefonen verre, fordi auto-capture har et 8-sekundersvindu.
    rec[("meta", "sek")] = "%.1f" % (time.time() - t0)
    return rec, p.stdout.strip()


def verdict(stdout):
    if stdout == "__TIMEOUT__":
        return "TIDSGRENSE>%ds" % RUN_TIMEOUT
    m = re.search(r'"status":"(\w+)"', stdout or "")
    status = m.group(1) if m else "?"
    if status != "OK":
        return status
    n = len(re.findall(r'\{"x":', stdout))
    s = re.search(r'"sum_integer":(\d+)', stdout)
    return "OK %s/%s" % (n, s.group(1) if s else "?")


def main():
    if not CLI.exists():
        print("Mangler", CLI)
        return 1
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    filt = sys.argv[2] if len(sys.argv) > 2 else ""
    imgs = sorted(p for p in IMGD.glob("*.jpg") if filt in p.name)
    if not imgs:
        print("Ingen bilder matchet", filt)
        return 1

    print("# Stadielokalisering under +-1 LSB, R=%d kjoeringer per bilde" % R)
    print("# Stoey: PNG, uniform {-1,0,+1} per piksel/kanal, seed %d, k=0 uforstyrret" % SEED)
    print("# DISKRET felt med >1 verdi = stadiet har slaatt om. Kontinuerlig = spredning.")
    print()

    first_flip = {}
    raw = []
    degenerate = []
    for img_path in imgs:
        name = img_path.stem[:24]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print("%-24s KUNNE IKKE LESES" % name)
            continue
        rng = np.random.default_rng(SEED)
        tmp = Path(tempfile.mkdtemp(prefix="bf_lsb_"))
        recs, verdicts = [], []
        try:
            for k in range(R):
                p = tmp / ("v%d.png" % k)
                if k == 0:
                    cv2.imwrite(str(p), img)
                else:
                    n = rng.integers(-1, 2, img.shape, dtype=np.int16)
                    cv2.imwrite(str(p), np.clip(img.astype(np.int16) + n, 0, 255)
                                .astype(np.uint8))
                rec, out = run_one(p)
                recs.append(rec)
                verdicts.append(verdict(out))
                p.unlink()
        finally:
            for leftover in tmp.glob("*"):
                leftover.unlink()
            tmp.rmdir()

        uv = sorted(set(verdicts))
        answer_part = partition(verdicts)
        has_power = informative(answer_part, R)
        raw.append({"bilde": name, "svar": verdicts,
                    "rec": [{"%s.%s" % k: v for k, v in r.items()} for r in recs]})
        order = [(s, f) for s, _, fl in LADDER for f, _ in fl]
        order += [(s, "n") for s, _ in COUNTED]

        first_struct = None   # foerste STRUKTURELLE omslag i stigen
        first_align = None    # foerste felt som deler kjoeringene som svaret
        lines = []
        for key in order:
            vals = [r.get(key) for r in recs]
            present = [v for v in vals if v is not None]
            if not present:
                continue
            label = "%s.%s" % key
            complete = len(present) == len(vals)
            uniq = sorted(set(present))
            is_pop = key in POPULATION
            align = False
            if DISCRETE.get(key):
                if len(uniq) > 1:
                    if complete and has_power:
                        align = partition(vals) == answer_part
                    kind = "tellerdrift" if is_pop else "OMSLAG"
                    if not is_pop and first_struct is None:
                        first_struct = label
                    if is_pop:
                        fl = [float(v) for v in present]
                        lines.append("    %-11s %-18s %.4g..%.4g (spenn %.3g)"
                                     % (kind, label, min(fl), max(fl), max(fl) - min(fl)))
                    else:
                        lines.append("    %-11s %-18s %s%s"
                                     % (kind, label, " ".join(uniq),
                                        "   <== deler som svaret" if align else ""))
            else:
                fl = [float(v) for v in present]
                spread = max(fl) - min(fl)
                if spread > 0:
                    if complete and has_power:
                        align = aligned_continuous(fl, answer_part)
                    lines.append("    drift       %-18s spenn %.4g (%.5g..%.5g)%s"
                                 % (label, spread, min(fl), max(fl),
                                    "   <== deler som svaret" if align else ""))
            if align and first_align is None:
                first_align = label
            if not complete:
                lines.append("    MANGLER     %-18s i %d av %d kjoeringer"
                             % (label, len(vals) - len(present), len(vals)))

        if len(uv) == 1:
            stabil = "STABIL"
        elif not has_power:
            stabil = "USTABIL(%d svar) - ALLE ULIKE, testen har ingen kraft" % len(uv)
        else:
            stabil = "USTABIL(%d svar)" % len(uv)
        print("%-24s %s" % (name, stabil))
        print("    svar: %s" % " | ".join(verdicts))
        print("    foerste strukturelle omslag : %s" % (first_struct or "-"))
        print("    foerste felt som deler likt : %s" % (first_align or "-"))
        for ln in lines:
            print(ln)
        print()
        sys.stdout.flush()   # en lang serie skal ikke miste alt paa en krasj
        if len(uv) > 1:
            if has_power:
                first_flip.setdefault(first_align or "(ingen deler likt)", []).append(name)
            else:
                degenerate.append(name)

    import json
    out_json = Path("_lsb_stages_raw.json")
    out_json.write_text(json.dumps(raw, indent=1), encoding="utf-8")

    n_inf = sum(len(v) for v in first_flip.values())
    print("===== OPPSUMMERING =====")
    print("Tidligste stadium som deler kjoeringene likt som svaret")
    print("(kun de %d ustabile bildene der testen HAR kraft - dvs. minst to" % n_inf)
    print(" kjoeringer deler svar, saa det finnes en gruppering aa forklare):")
    for k in sorted(first_flip, key=lambda x: -len(first_flip[x])):
        print("  %-26s %2d bilder: %s" % (k, len(first_flip[k]),
                                          ", ".join(n[-6:] for n in first_flip[k])))
    if degenerate:
        print()
        print("%d bilder ga R ULIKE svar paa R kjoeringer - maksimalt ustabile." % len(degenerate))
        print("Der er svarpartisjonen bare energrupper, og da matcher ethvert felt")
        print("med R ulike verdier. Testen er derfor UTELATT for dem, ikke bestaatt:")
        print("  " + ", ".join(n[-6:] for n in degenerate))
    print()
    print("Raadata per kjoering: %s (analysen kan gjoeres om uten ny CLI-kjoering)" % out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
