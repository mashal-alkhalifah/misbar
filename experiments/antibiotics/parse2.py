import sys, re, pickle, gc, time, resource
import pdfplumber

DRUGS = ["AMP","CPR","ERY","DOX","TMP","FOX","FUS","STR"]
LABEL = re.compile(r'^((?:[A-Z]{3}\d){2,6})$')
NUMBER = re.compile(r'^-?\d+(?:\.\d+)?$')

def parse_page(pg):
    words = pg.extract_words(y_tolerance=0.4, x_tolerance=0.3)
    rows = {}
    for w in words:
        rows.setdefault(round(w['top'], 1), []).append(w)
    out, tops, i = [], sorted(rows), 0
    while i < len(tops):
        rw = sorted(rows[tops[i]], key=lambda w: w['x0'])
        if not rw or not LABEL.match(rw[0]['text']):
            i += 1; continue
        label = rw[0]['text']
        cols = [(w['x0'], w['text']) for w in rw[1:] if '+' in w['text'] or w['text'] in DRUGS]
        reps = []
        for k in (1, 2, 3):
            if i + k >= len(tops): break
            dr = sorted(rows[tops[i+k]], key=lambda w: w['x0'])
            if dr and LABEL.match(dr[0]['text']): break
            reps.append([(w['x0'], w['text']) for w in dr if NUMBER.match(w['text'])])
        if cols and reps:
            out.append((label, cols, reps))
        i += 1 + len(reps)
    return out

def align(cols, rep, tol=6.0):
    if len(rep) == len(cols):
        return {c[1]: float(t) for c, (_, t) in zip(cols, rep)}
    vals = {}
    for x, t in rep:
        best = min(cols, key=lambda c: abs(c[0] - x))
        if abs(best[0] - x) <= tol:
            vals[best[1]] = float(t)
    return vals

def run(lo, hi, out_path):
    recs, bad, t0 = [], 0, time.time()
    for pi in range(lo, hi):
        with pdfplumber.open('data.pdf', pages=[pi+1]) as pdf:
            pg = pdf.pages[0]
            for label, cols, reps in parse_page(pg):
                drugs = re.findall(r'([A-Z]{3})(\d)', label)
                per = [align(cols, r) for r in reps]
                if not per: bad += 1; continue
                keep = [n for n in set().union(*[set(p) for p in per]) if all(n in p for p in per)]
                if len(keep) < 20: bad += 1; continue
                recs.append(dict(label=label, doses={d: int(l) for d, l in drugs},
                                 values={n: [p[n] for p in per] for n in keep}))
        if (pi+1-lo) % 10 == 0:
            mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
            print(f"  page {pi+1}  blocks {len(recs)}  rss {mb:.0f}MB  {time.time()-t0:.0f}s", flush=True)
        gc.collect()
    pickle.dump(recs, open(out_path,'wb'))
    print(f"pages {lo}-{hi}: blocks {len(recs)} discarded {bad} -> {out_path}", flush=True)

if __name__ == '__main__':
    run(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
