"""Per-channel summary of interp_head/r_local/h5_all/result.json (new decoder on the 7 structural sets, 50 % of the nodes withheld)."""
import json, os, statistics as st
here = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(here, '..', 'interp_head', 'r_local', 'h5_all', 'result.json'), encoding='utf-8'))
ch = [(s, c, m) for s in r for c, m in r[s].items()]
names = [k for k in ch[0][2] if k != 'n']
poly = [n for n in names if n.startswith('poly_')]
print(len(ch), 'channels; methods', names)
for key in ('l1', 'l2'):
    print('\n== rel-%s %%' % key.upper())
    print('%-24s %9s %9s %9s' % ('method', 'set-mean', 'ch-mean', 'ch-median'))
    for n in names:
        v = [m[n][key] for _, _, m in ch]
        sm = st.mean(st.mean(m[n][key] for m in r[s].values()) for s in r)
        print('%-24s %9.3f %9.3f %9.3f' % (n, sm, st.mean(v), st.median(v)))
    for n in ('head_mix_k24', 'head_mix_k24_dir', 'head_mix_k24_dir_tok'):
        d = sum(m[n][key] < m['direct'][key] for _, _, m in ch)
        ref = 'poly_deg2_k24'
        w = sum(m[n][key] < 0.98 * m[ref][key] for _, _, m in ch); l = sum(m[n][key] > 1.02 * m[ref][key] for _, _, m in ch)
        b = [min(m[p][key] for p in poly) for _, _, m in ch]
        w2 = sum(m[n][key] < 0.98 * x for (_, _, m), x in zip(ch, b)); l2 = sum(m[n][key] > 1.02 * x for (_, _, m), x in zip(ch, b))
        print('%-22s better than direct %d/%d | vs %s: better %d, worse %d (2 %% margin) | vs best polynomial per channel: better %d, worse %d' % (n, d, len(ch), ref, w, l, w2, l2))
print('\nper channel rel-L1: direct | best polynomial | mix_dir | node')
for s, c, m in ch:
    b = min(m[p]['l1'] for p in poly)
    print('%-5s %-18s %8.3f %8.3f %8.3f %8.3f %s' % (s, c, m['direct']['l1'], b, m['head_mix_k24_dir']['l1'], m['node']['l1'], 'WORSE than poly' if m['head_mix_k24_dir']['l1'] > 1.02 * b else ''))
print('\nwithout the 0/1 label `fixed`: mean over the sets of the channel mean, rel-L1 %')
for n in names:
    print('%-24s %8.3f  ' % (n, st.mean(st.mean(m[n]['l1'] for c, m in r[s].items() if c != 'fixed') for s in r)) + ' '.join('%s %.3f' % (s, st.mean(m[n]['l1'] for c, m in r[s].items() if c != 'fixed')) for s in r))
