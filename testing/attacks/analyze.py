"""Prints the tables of README-ATTACKS.md from the results of experiments.py."""
from common import *
import json, collections
from scipy.stats import rankdata

def auc(neg, pos):
    r = rankdata(np.concatenate([neg, pos]))
    return (r[len(neg):].sum() - len(pos)*(len(pos)+1)/2) / (len(neg)*len(pos))

def structural():
    from aletheialib import attacks as A
    img = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in read_csv("structural.csv"):
        for a in ["spa", "rs", "ws", "aump_stat", "aump_payload"]:
            v = float(r[a])   # NaN: AUMP without blocks to analyze, counted as 0
            img[(r["dataset"], r["cond"], r["file"])][a].append(0.0 if np.isnan(v) else v)
    any_ch = lambda a, t: (lambda k: max(img[k][a]) >= t)
    verdict = lambda k: A.lsbr_decision(img[k]["ws"], img[k]["aump_stat"]) == "stego"
    gray_rule = (f"WS >= {A.LSBR_THRESHOLD:g} and AUMP >= {A.LSBR_AUMP_GRAY:g}, "
                 f"or WS >= {A.LSBR_GRAY_WS_ALONE:g}")
    color_rule = (f"WS >= {A.LSBR_ALL_THRESHOLD:g} in the 3 channels or >= {A.LSBR_ONE_THRESHOLD:g} "
                  f"in one, and AUMP >= {A.LSBR_AUMP_COLOR:g} in some channel")
    stego = ["lsbr005", "lsbr010", "lsbr020", "lsbr040", "seq010", "blue010", "blue040", "lsbm040"]
    print("\n## Structural attacks: % of covers reported as cover, % of stego images reported as stego")
    print("| Set (images) | Attack | Threshold | Covers | " + " | ".join(stego) + " |")
    print("|---" * (4 + len(stego)) + "|")
    for ds in LSB_SETS:
        keys = {c: [k for k in img if k[0] == ds and k[1] == c] for c in LSB_COND_ORDER}
        gray = len(img[keys["cover"][0]]["ws"]) == 1
        rows = [("SPA", "SPA >= 0.05 in some channel", any_ch("spa", .05)),
                ("RS", "RS >= 0.05 in some channel", any_ch("rs", .05)),
                ("WS", "WS >= 0.05 in some channel", any_ch("ws", .05)),
                ("AUMP", f"AUMP >= {A.AUMP_THRESHOLD} in some channel", any_ch("aump_stat", A.AUMP_THRESHOLD)),
                ("**Verdict**", gray_rule if gray else color_rule, verdict)]
        for i, (name, th, f) in enumerate(rows):
            pct = lambda c: np.mean([f(k) for k in keys[c]])*100
            cells = [f"{100-pct('cover'):.1f}%"] + [f"{pct(c):.1f}%" if keys[c] else "-" for c in stego]
            label = f"{ds} ({len(keys['cover'])})" if i == 0 else ""
            print(f"| {label} | {name} | {th} | " + " | ".join(cells) + " |")
        unrel = np.mean([min(img[k]["ws"]) <= A.LSBR_NEGATIVE for k in keys["cover"]])*100
        print(f"|  | (no verdict on {unrel:.1f}% of the covers) |")
    print("\n## Payload estimation (median / mean absolute error, average of the channels)")
    for ds in LSB_SETS:
        for a in ["spa", "rs", "ws", "aump_payload"]:
            line = f"{ds:10} {a:12}"
            for c in ["lsbr005", "lsbr010", "lsbr020", "lsbr040"]:
                ks = [k for k in img if k[0] == ds and k[1] == c]
                est = np.array([np.mean(img[k][a]) for k in ks])
                line += f" | {c} {np.median(est):.3f} / {np.mean(np.abs(est-int(c[4:])/100)):.3f}"
            print(line)

def calibration():
    print("\n## Calibration attack to F5 (current rule; without correction in parentheses)")
    by = collections.defaultdict(list)
    for r in read_csv("calibration.csv"):
        by[r["cond"]].append(r)
    for cond in sorted(by):
        rs = [r for r in by[cond] if r["quality"] != "INVALID"]
        cur, none, gated = [], [], []
        for r in rs:
            sb, se = float(r["single_beta"]), float(r["single_err"])
            q = int(r["quality"]) if r["quality"] not in ("", "None") else None
            cand = [d for d in json.loads(r["doubles"]) if q is None or abs(d[0]-q) > 2]
            best = min(cand, key=lambda d: d[2]) if cand else None
            none.append(sb)
            cur.append(best[1] if best and best[2] < .8*se else sb)
            gated.append(best[1] if best and float(r["dc_stat"]) > .09 else sb)
        p = lambda v: np.mean(np.array(v) > .10)*100
        print(f"{cond:10} n={len(rs):3} invalid={len(by[cond])-len(rs)}  {p(cur):5.1f}%  ({p(none):5.1f}%)  "
              f"[correction only with double compression detected: {p(gated):5.1f}%]")

def double():
    rows = read_csv("double.csv")
    print("\n## Double compression")
    for q1 in sorted({r["q1"] for r in rows}):
        s = [float(r["stat"]) > .09 for r in rows if r["q1"] == q1 and r["q2"] == ""]
        line = f"first quality {q1}: single FP {np.mean(s)*100:5.1f}% (n={len(s)})"
        for q2 in ["75", "80", "90", "95"]:
            d = [float(r["stat"]) > .09 for r in rows if r["q1"] == q1 and r["q2"] == q2]
            line += f" | ->{q2} {np.mean(d)*100:5.1f}%"
        print(line)
        for q2 in ["75", "80", "90", "95"]:
            e = [int(r["first_est"]) for r in rows if r["q1"] == q1 and r["q2"] == q2 and r["first_est"]]
            if e:
                print(f"   first quality estimate {q1}->{q2}: within 2 in {np.mean(np.abs(np.array(e)-int(q1)) <= 2)*100:.0f}% (n={len(e)}, median {int(np.median(e))})")

if __name__ == "__main__":
    structural(); calibration(); double()
    print("\n## Data after the end and metadata\n" + open(f"{E}/files.txt").read())
