"""check.py (from LooseQualia4): before building on slots, find out which slot FLUX takes a modifier from.

    python3.13 check.py          # Qwen3-4B + FLUX.2 klein, ~370 pictures, ~15 min on an RTX 3060
    python3.13 check.py --tiny   # random tiny models: plumbing only

For "a photograph of the <mod> <thing>" against the same sentence with a placeholder, "the thing <thing>":

  words          the real sentence                                   (what saying it does)
  mod row        placeholder sentence; FLUX's three reads of the modifier's slot copied in from the real one
  noun rows      the same, but the noun's slots copied in instead     (the noun's state, which has seen the modifier)
  only 8/17/26   the modifier's slot copied into one reader only
  write @2/8/17  inside Qwen: the modifier's exact state written over the placeholder after that block
  both slots     LooseQualia4 as used: modifier AND thing written as concept states after block 8
  random @8      a word-space vector of the same length written into the modifier's slot

Graded by SigLIP as in VisualPathAtlas: d = how far the picture moved toward "the <mod> <thing>" and away from
"the <thing>", beyond the placeholder picture on the same seed; hit = d above the 95th percentile of the random
writes and the thing still recognised. Writes runs/<time>_check/ with check.html, report.txt, results.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import bridge
from slots import Slots, save_gif

HERE = os.path.dirname(os.path.abspath(__file__))
MODS = ['ancient', 'abandoned', 'golden', 'snowy', 'underwater', 'overgrown']
THINGS = ['lighthouse', 'piano', 'teapot', 'windmill', 'violin']
OTHERS = ['castle', 'bicycle', 'clock', 'ship', 'tree', 'owl', 'train', 'bridge']   # for "is it still the thing"
KINDS = ['words', 'mod row', 'noun rows', 'only 8', 'only 17', 'only 26', 'write @2', 'write @8', 'write @17',
         'both slots', 'random @8']
SLIDE = [('ancient', 'underwater'), ('golden', 'snowy')]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tiny', action='store_true')
    p.add_argument('--size', type=int, default=384)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--out', default=os.path.join(HERE, 'runs'))
    a = p.parse_args(argv)
    out = os.path.join(a.out, time.strftime('%Y%m%d-%H%M%S') + ('_tiny' if a.tiny else '') + '_check')
    os.makedirs(os.path.join(out, 'img'), exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f'{time.strftime("%H:%M:%S")} {m}', flush=True)

    if a.tiny:
        import tiny
        br, eye, size, model = tiny.bridge(), tiny.eye(), 64, 'tiny random stand-ins'
    else:
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        log(f'device: {dev}' + (f' ({torch.cuda.get_device_name(0)})' if dev == 'cuda' else '  <- no CUDA, very slow'))
        br, model, size = bridge.load(dev), bridge.MODEL_ID, a.size
        eye = bridge.load_eye('cpu')
    br.empty_tail()
    H = br.hidden
    R = br.read_blocks
    blocks = {'write @2': min(2, R[0]), 'write @8': R[0], 'write @17': R[1]}
    sl = Slots(br)
    pal = np.array([sl.states[w] - sl.mu for w in sl.states])
    rng = np.random.default_rng(0)

    jobs = []                                   # (tags, words)

    def add(words, **tags):
        jobs.append((dict(tags, id=len(jobs)), words))

    singles = []
    for x in THINGS:
        b0 = br.encode(f'the {bridge_placeholder()} {x}')
        add(b0['words'], kind='placeholder', thing=x)
        for m in MODS:
            w = br.encode(f'the {m} {x}', capture=list(blocks.values()), slots='words')
            add(w['words'], kind='words', mod=m, thing=x)
            same = w['e'] == b0['e']                     # the modifier is one token, like the placeholder
            mod_pos = br.positions(f'the {m} {x}', [(4, 4 + len(m))])[0]
            ph_pos = br.positions(f'the {bridge_placeholder()} {x}', [(4, 4 + len(bridge_placeholder()))])[0]
            if same:
                singles.append(m)
                rows = lambda idx, streams=(0, 1, 2): mix_rows(b0['words'], w['words'], idx, streams, H)
                add(rows([mod_pos]), kind='mod row', mod=m, thing=x)
                add(rows(list(range(mod_pos + 1, w['e']))), kind='noun rows', mod=m, thing=x)
                for k, name in enumerate(('only 8', 'only 17', 'only 26')):
                    add(rows([mod_pos], (k,)), kind=name, mod=m, thing=x)
            for name, b in blocks.items():
                state = w['cap'][b][mod_pos - w['s']]
                add(br.encode(f'the {bridge_placeholder()} {x}', writes=[(b, ph_pos, state)])['words'],
                    kind=name, mod=m, thing=x)
            add(sl.words([dict(a=m), dict(a=x)]), kind='both slots', mod=m, thing=x)
            r = rng.standard_normal(len(pal)) @ pal
            r = sl.mu + r / np.linalg.norm(r) * np.linalg.norm(sl.states[m] - sl.mu)
            add(br.encode(f'the {bridge_placeholder()} {x}', writes=[(R[0], ph_pos, r)])['words'],
                kind='random @8', mod=m, thing=x)
    for m1, m2 in SLIDE:
        for x in THINGS[:2]:
            for i, t in enumerate(np.linspace(0, 1, 7)):
                add(sl.words([dict(a=m1, b=m2, t=float(t)), dict(a=x)]), kind='slide', mod=f'{m1}>{m2}', thing=x,
                    t=round(float(t), 3), frame=i)
    log(f'{len(jobs)} pictures encoded ({time.time() - t0:.0f} s); one-token modifiers: {sorted(set(singles))}')

    embs, items = [], []
    for i, (tags, words) in enumerate(jobs):
        img = br.paint(words, size, a.seed)
        tags['img'] = f"img/{tags['id']}.jpg"
        img.save(os.path.join(out, tags['img']), quality=88)
        tags['_pil'] = img if tags['kind'] == 'slide' else None
        embs.append(eye.images([img])[0])
        items.append(tags)
        if i in (4, 49) or (i + 1) % 100 == 0:
            per = (time.time() - t0) / (i + 1)
            log(f'  {i + 1}/{len(jobs)}  ~{per * (len(jobs) - i - 1) / 60:.1f} min left')
    br.swap.release()

    # ------------------------------------------------------------------ grading
    texts = [f'{bridge.CARRIER} the {x}' for x in THINGS + OTHERS]
    tix = {}
    for m in MODS:
        for x in THINGS:
            tix[m, x] = len(texts)
            texts.append(f'{bridge.CARRIER} the {m} {x}')
    T = eye.text(texts)
    for it, e in zip(items, embs):
        it['e'] = e
    base = {it['thing']: it['e'] for it in items if it['kind'] == 'placeholder'}

    def d(it):
        m, x = it['mod'], it['thing']
        f = lambda e: e @ T[tix[m, x]] - e @ T[THINGS.index(x)]
        return float(f(it['e']) - f(base[x]))

    def keep(it):
        return (THINGS + OTHERS)[int(np.argmax(T[:len(THINGS) + len(OTHERS)] @ it['e']))] == it['thing']

    graded = [it for it in items if it['kind'] in KINDS]
    for it in graded:
        it['d'], it['keep'] = round(d(it), 4), bool(keep(it))
    for it in items:
        if it['kind'] in ('placeholder', 'slide'):
            it['keep'] = bool(keep(it))
    tau = {m: float(np.percentile([it['d'] for it in graded if it['kind'] == 'random @8' and it['mod'] == m], 95))
           for m in MODS}
    for it in graded:
        it['hit'] = bool(it['d'] > tau[it['mod']] and it['keep'])
    table = {}
    for k in KINDS:
        row = {}
        for m in MODS + ['all']:
            its = [it for it in graded if it['kind'] == k and (m == 'all' or it['mod'] == m)]
            row[m] = dict(d=float(np.mean([it['d'] for it in its])), hit=float(np.mean([it['hit'] for it in its])),
                          n=len(its)) if its else None
        table[k] = row
    wd = table['words']['all']['d']
    # the slides: does the picture move steadily from one modifier toward the other?
    slides = {}
    for m1, m2 in SLIDE:
        for x in THINGS[:2]:
            fr = sorted([it for it in items if it['kind'] == 'slide' and it['mod'] == f'{m1}>{m2}' and it['thing'] == x],
                        key=lambda it: it['t'])
            toward = [float(it['e'] @ (T[tix[m2, x]] - T[tix[m1, x]])) for it in fr]
            slides[f'{m1}>{m2} {x}'] = dict(toward=toward, steady=bool(toward[-1] > toward[0] + 0.005 and all(b >= a - 0.003 for a, b in zip(toward, toward[1:]))),
                                            frames=[it['img'] for it in fr])
            save_gif([it['_pil'] for it in fr], os.path.join(out, f'slide_{m1}_{m2}_{x}.gif'))
    res = dict(model=model, size=size, seed=a.seed, minutes=round((time.time() - t0) / 60, 1), n=len(items),
               mods=MODS, things=THINGS, one_token=sorted(set(singles)), kinds=KINDS, table=table, tau=tau,
               words_d=wd, slides=slides, reads=list(R), writes=blocks)
    clean = [{k: v for k, v in it.items() if k not in ('e', '_pil')} for it in items]
    with open(os.path.join(out, 'results.json'), 'w') as f:
        json.dump(dict(res, items=clean), f, indent=1, default=float)
    rep = report(res)
    with open(os.path.join(out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(rep)
    page(out, res, clean)
    print(rep)
    log(f'done: {os.path.join(out, "check.html")}')
    return out


def bridge_placeholder():
    from slots import PLACEHOLDER
    return PLACEHOLDER


def mix_rows(clean, changed, idx, streams, H):
    out = clean.clone()
    for i in idx:
        for k in streams:
            out[i, k * H:(k + 1) * H] = changed[i, k * H:(k + 1) * H]
    return out


def report(r):
    f = lambda v, p=3: '  -  ' if v is None else f'{v:.{p}f}'
    L = [f"LooseQualia5 check  {r['model']}  {r['n']} pictures  {r['minutes']} min",
         f"one-token modifiers (row copies possible): {', '.join(r['one_token']) or 'none'}",
         'd = shift toward "the <mod> <thing>" beyond the placeholder picture (SigLIP); hit = above the 95th '
         'percentile of random writes, thing kept', '',
         f"{'':12s}" + ''.join(f'{m:>12s}' for m in r['mods'] + ['all']) + '   of words']
    for k in r['kinds']:
        row = r['table'][k]
        cells = ''.join(f"{(f(row[m]['d']) + '/' + f(row[m]['hit'], 1)) if row[m] else '-':>12s}" for m in r['mods'] + ['all'])
        frac = row['all']['d'] / r['words_d'] if row['all'] and r['words_d'] > 0 else None
        L.append(f'{k:12s}{cells}   {f(frac, 2)}')
    L += ['', 'slides (modifier slot moving from one concept to another; SigLIP projection should rise):']
    for k, v in r['slides'].items():
        L.append(f"{k:28s} {' '.join(f'{t:+.3f}' for t in v['toward'])}  {'steady' if v['steady'] else 'not steady'}")
    return '\n'.join(L) + '\n'


def page(out, res, items):
    data = json.dumps(dict(res=res, items=items), default=float).replace('</', '<\\/')
    with open(os.path.join(out, 'check.html'), 'w', encoding='utf-8') as f:
        f.write(CHECK_PAGE.replace('__DATA__', data))


CHECK_PAGE = r'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>LooseQualia5 check</title><style>
body{margin:0;background:#06080d;color:#dfe4ee;font:15px/1.5 system-ui,Segoe UI,sans-serif;padding:40px 5vw}
h1{font-size:40px;margin:0;background:linear-gradient(90deg,#fff,#f3d39b,#8fe3da);-webkit-background-clip:text;color:transparent}
.m{color:#7d879e}table{border-collapse:collapse;font-size:13px;margin:18px 0}td,th{padding:6px 10px;border-bottom:1px solid #1c2333;text-align:right}
th{color:#7d879e;font-weight:500}td:first-child{text-align:left}.hit{color:#7ee0a1}
.g{display:grid;gap:8px;align-items:center;margin:10px 0 30px}.g img{width:100%;border-radius:10px;display:block}
.c{position:relative}.c span{position:absolute;right:6px;bottom:4px;font-size:11px;text-shadow:0 1px 3px #000}
.h{font-size:12px;color:#7d879e;text-align:center}.btn button{background:#0e1320;color:#7d879e;border:1px solid #1c2333;border-radius:8px;padding:6px 12px;margin:0 6px 6px 0;cursor:pointer}
.btn button.on{background:#f3b35b;color:#000}.s{display:flex;gap:6px;margin:6px 0 20px}.s img{width:12%;border-radius:8px}
</style></head><body><h1>LooseQualia5 · check</h1><p class="m" id="meta"></p>
<p>Which slot does FLUX take a modifier from, and does a modifier written as a state into its own slot paint?
Cells: mean d / hit rate. Green: hit rate above 50%.</p><div id="tab"></div>
<h2>Pictures</h2><div class="btn" id="mods"></div><div id="grid" class="g"></div>
<h2>Slides</h2><p class="m">The modifier slot moves from one concept to another in 7 steps; the thing slot stays.</p><div id="slides"></div>
<script>const D=__DATA__,R=D.res,I=D.items;const f=(v,p=3)=>v==null?'–':(+v).toFixed(p);
document.getElementById('meta').textContent=`${R.model} · ${R.n} pictures · ${R.minutes} min · ${R.size}px · one-token modifiers: ${R.one_token.join(', ')||'none'}`;
let h='<table><tr><th></th>'+R.mods.map(m=>`<th>${m}</th>`).join('')+'<th>all</th></tr>';
for(const k of R.kinds){h+=`<tr><td>${k}</td>`;for(const m of [...R.mods,'all']){const c=R.table[k][m];h+=c?`<td class="${c.hit>.5?'hit':''}">${f(c.d)} / ${Math.round(100*c.hit)}%</td>`:'<td>–</td>'}h+='</tr>'}
document.getElementById('tab').innerHTML=h+'</table>';
function grid(m){const g=document.getElementById('grid');const cols=['placeholder',...R.kinds];g.style.gridTemplateColumns=`90px repeat(${cols.length},1fr)`;
 let s='<div></div>'+cols.map(c=>`<div class="h">${c}</div>`).join('');
 for(const x of R.things){s+=`<div>${x}</div>`;for(const k of cols){const it=I.find(i=>i.kind==k&&i.thing==x&&(k=='placeholder'||i.mod==m));
  s+=it?`<div class="c"><img src="${it.img}" title="${k}: d ${f(it.d)}"><span class="${it.hit?'hit':''}">${it.d==null?'':f(it.d,2)}</span></div>`:'<div></div>'}}
 g.innerHTML=s}
const mb=document.getElementById('mods');R.mods.forEach((m,i)=>{const b=document.createElement('button');b.textContent=m;if(!i)b.className='on';
 b.onclick=()=>{[...mb.children].forEach(c=>c.className='');b.className='on';grid(m)};mb.append(b)});grid(R.mods[0]);
document.getElementById('slides').innerHTML=Object.entries(R.slides).map(([k,v])=>`<div><b>${k}</b> <span class="m">${v.steady?'steady':'not steady'}</span><div class="s">${v.frames.map(s=>`<img src="${s}">`).join('')}</div></div>`).join('');
</script></body></html>'''


if __name__ == '__main__':
    main()
