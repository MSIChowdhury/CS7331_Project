# Does the existing data prove (1) no backbone speedup and (2) latency-bound backbones? Reads only committed data.
import csv, glob, json, random, re, statistics as st, collections
random.seed(0)
CFG = {'pointpillars_kitti':'2026-11-01-pointpillars_kitti','second_kitti':'2026-11-01-second_kitti',
       'pointpillars_nuscenes':'2026-11-02-pointpillars_nuscenes','dsvt_kitti':'2026-11-03-dsvt_kitti'}

print('== (1) backbone-stage speedup vs matched FP16, 95% bootstrap CI over 200 frames')
for name, d in CFG.items():
    base = f'experiments/phase_b/{d}'
    per = collections.defaultdict(dict)  # job -> frame -> backbone marginal ms
    for f in glob.glob(f'{base}/shards/*/results.csv'):
        job = f.split('/')[-2].rsplit('-f0', maxsplit=1)[0]
        rows = {}
        for r in csv.DictReader(open(f)):
            rows[(r['frame_id'], r['stage'], r['measurement'])] = float(r['latency_median_ms'])
        for (fr, stage, m), v in rows.items():
            if stage == 'backbone' and m == 'ablation':
                per[job][fr] = rows[(fr, 'full', 'full')] - v
    matched = {}
    for job in per:
        if '-matched-' in job:
            for t in job.split('-matched-')[1].split('-'): matched[t] = job
    out = []
    for tier in ('bf16', 'fp8', 'int8', 'fp4'):
        ref = per[matched.get(tier, 'fp16')]; cur = per[tier]
        frames = sorted(set(ref) & set(cur))
        sp = lambda fs: sum(ref[f] for f in fs) / sum(cur[f] for f in fs)
        boots = sorted(sp([random.choice(frames) for _ in frames]) for _ in range(2000))
        out.append(f'{tier} {sp(frames):.2f} [{boots[50]:.2f},{boots[1949]:.2f}]')
    print(f'  {name:22s}', '  '.join(out))

print('\n== (2) per-kernel Speed-of-Light classification (T5, 1 profiled pass of 1 frame)')
TAIL = re.compile(r'"([^"]*)",' + r'"[^"]*",' * 7 + r'"([^"]*)","([^"]*)","([^"]*)"$')
def kernels(path):
    k = collections.defaultdict(dict)
    for line in open(path):
        m = re.match(r'^"(\d+)",', line)
        if not m: continue
        t = TAIL.search(line.rstrip('\n'))
        name, metric, unit, val = t.groups()
        k[m.group(1)]['name'] = re.split(r'[<(]', name.replace('void ', ''), maxsplit=1)[0].strip()
        k[m.group(1)][metric] = float(val.replace(',', ''))
    return list(k.values())
D, S, Dr = 'gpu__time_duration.sum', 'sm__throughput.avg.pct_of_peak_sustained_elapsed', 'dram__throughput.avg.pct_of_peak_sustained_elapsed'
cells = {}
for path in sorted(glob.glob('experiments/phase_b/2026-11-07-t5/*-gpu-backbone/counters.csv')):
    cell = path.split('/')[-2].replace('-gpu-backbone', '')
    ks = kernels(path); cells[cell] = ks
    tot = sum(k[D] for k in ks)
    lat = sum(k[D] for k in ks if max(k[S], k[Dr]) < 60) / tot
    mem = sum(k[D] for k in ks if max(k[S], k[Dr]) >= 60 and k[Dr] > k[S]) / tot
    short = sum(1 for k in ks if k[D] < 10_000) / len(ks)
    med = st.median(k[D] for k in ks) / 1000
    print(f'  {cell:42s} time latency-bound {100*lat:5.1f}%  memory {100*mem:5.1f}%  compute {100*(1-lat-mem):5.1f}%  '
          f'kernels<10us {100*short:4.0f}%  median kernel {med:6.1f}us')

print('\n== (3) where FP4 extra kernel time goes vs its FP16* (two largest additions, two largest savings, ms)')
pairs = {'pointpillars_kitti':'pointpillars_kitti-fp16-matched-fp4','pointpillars_nuscenes':'pointpillars_nuscenes-fp16-matched-fp4',
         'second_kitti':'second_kitti-fp16-matched-bf16','dsvt_kitti':'dsvt_kitti-fp16-matched-fp8'}
for c, ref in pairs.items():
    agg = lambda ks: collections.Counter({n: sum(k[D] for k in ks if k['name'] == n) for n in {k['name'] for k in ks}})
    a, b = agg(cells[c + '-fp4']), agg(cells[ref])
    diff = {n: (a[n] - b[n]) / 1e6 for n in set(a) | set(b)}
    total = sum(diff.values())
    top = sorted(diff.items(), key=lambda x: -x[1])[:2] + sorted(diff.items(), key=lambda x: x[1])[:2]
    print(f'  {c}: +{total:.2f} ms;', '; '.join(f'{n[:60]} {v:+.2f}' for n, v in top))

print('\n== (4) FP4 GEMM vs FP16* GEMM, and packing (ms, kernel count)')
for c, ref in pairs.items():
    t = lambda ks, n: (sum(k[D] for k in ks if k['name'] == n) / 1e6, sum(1 for k in ks if k['name'] == n))
    f4, f16 = cells[c + '-fp4'], cells[ref]
    g4 = tuple(map(sum, zip(t(f4, 'cutlass::device_kernel'), t(f4, 'cutlass::Kernel2'))))
    g16 = tuple(map(sum, zip(t(f16, 'cutlass::device_kernel'), t(f16, 'cutlass::Kernel2'))))
    pk = t(f4, 'pack_two_level')
    tot4, tot16 = sum(k[D] for k in f4) / 1e6, sum(k[D] for k in f16) / 1e6
    print(f'  {c:22s} GEMM FP16* {g16[0]:.2f} ({g16[1]}) -> FP4 {g4[0]:.2f} ({g4[1]}) = {g16[0]/g4[0]:.2f}x | '
          f'pack {pk[0]:.2f} ms ({pk[1]} launches, {100*pk[0]/tot4:.0f}% of FP4 kernel time) | '
          f'FP4 w/o pack {tot16/(tot4-pk[0]):.2f}x vs FP16*')
