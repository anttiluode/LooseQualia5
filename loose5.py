"""LooseQualia5: four places to put a thought, each sliding on its own, through a big list of words.

    python3.13 loose5.py           # Qwen3-4B + FLUX.2 klein on the card; opens http://127.0.0.1:8044
    python3.13 loose5.py --tiny    # random tiny models: plumbing only

The picture is "a photograph of the <light> <character> <place> <thing>". Every slot is written after block 8
as a point in Qwen's space, not as a word. A slot can rest on a concept or slide toward another one while the other
slots stay where they are: the PaintBySlidingConcepts reset-and-slide, now one slot at a time.

New in LooseQualia5: ~13k words harvested from Qwen's own vocabulary (words.py) are read once at block 8 and
cached. Wander and "new destination" pick from them by distance from where the slot rests: a strangeness slider goes
from the nearest words to anywhere. Between painted frames, pictures are decoded from straight lines between FLUX's
latents, so slides glide. Every slide is saved as a GIF (and an MP4 if OpenCV is installed) in runs/.
"""
import argparse
import base64
import io
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

import bridge
import words as wordlist
from slots import PALETTE, ROLES, Slots, change, dump, even_slide, fill, save_gif, save_mp4

HERE = os.path.dirname(os.path.abspath(__file__))


def data_url(img):
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


class Studio:
    def __init__(self, sl, runs, size):
        self.sl, self.runs, self.size = sl, runs, size
        self.lock = threading.Lock()
        os.makedirs(runs, exist_ok=True)

    @staticmethod
    def active(slots):
        """The slots that are on, in role order, with their words cleaned; at least the thing."""
        out = []
        for role in ROLES:
            s = next((x for x in slots if x.get('role') == role), None)
            if s and s.get('on', True) and str(s.get('a', '')).strip():
                out.append(dict(role=role, a=str(s['a']).strip(), b=str(s.get('b') or '').strip() or None,
                                t=float(s.get('t', 0))))
        return out

    def paint(self, req):
        slots = self.active(req.get('slots', []))
        if not slots:
            return dict(error='turn on at least one slot')
        size, seed = int(req.get('size', self.size)), int(req.get('seed', 11))
        with self.lock:
            t0 = time.time()
            img = self.sl.paint_many([slots], size, seed)[0]
        return dict(img=data_url(img), label=Slots.label(slots), seconds=round(time.time() - t0, 1))

    def slide(self, req):
        """One slot from its 'a' to its 'b' in n frames; the other slots rest at their current t."""
        slots = self.active(req.get('slots', []))
        role = req.get('role')
        n = max(2, min(32, int(req.get('frames', 12))))
        size, seed = int(req.get('size', self.size)), int(req.get('seed', 11))
        k = next((i for i, s in enumerate(slots) if s['role'] == role), None)
        if k is None or not slots[k]['b']:
            return dict(error='that slot needs a "to" concept and must be on')
        even = bool(req.get('even', True)) and n >= 5
        smooth = max(0, min(8, int(req.get('smooth', 3))))
        a_word, b_word = slots[k]['a'], slots[k]['b']

        def frame_at(t):
            fr = [dict(s) for s in slots]
            fr[k]['t'] = float(t)
            return fr
        with self.lock:
            t0 = time.time()
            if even:
                ts, imgs, steps, lats = even_slide(self.sl, frame_at, n, size, seed)
            else:
                ts = [i / (n - 1) for i in range(n)]
                got = self.sl.paint_many([frame_at(t) for t in ts], size, seed, latent=True)
                imgs, lats = [g[0] for g in got], [g[1] for g in got]
                steps = [change(a, b) for a, b in zip(imgs, imgs[1:])]
            painted_s = time.time() - t0
            all_t, all_i, painted = fill(self.sl, ts, imgs, lats, smooth) if smooth else (ts, imgs, [True] * len(imgs))
            dist = self.sl.distance(a_word, b_word)
            rank = None
            if self.sl.unit is not None:
                d = self.sl.distances(a_word)
                rank = float((d < dist - 1e-6).mean())
        evenness = max(steps) / max(sum(steps), 1e-9)
        labels = [Slots.label(frame_at(t)) for t in all_t]
        d = os.path.join(self.runs, time.strftime('%Y%m%d-%H%M%S') + f'_slide_slot{ROLES.index(role) + 1}')
        os.makedirs(d, exist_ok=True)
        for i, (im, p) in enumerate(zip(all_i, painted)):
            im.save(os.path.join(d, f'{i:03d}{"" if p else "_between"}.jpg'), quality=92)
        step_ms = max(40, int(4200 / len(all_i)))
        save_gif(all_i, os.path.join(d, 'slide.gif'), fade=0, step=step_ms)
        mp4 = save_mp4(all_i, os.path.join(d, 'slide.mp4'))
        info = dict(slots=slots, role=role, slot=ROLES.index(role) + 1, seed=seed, size=size, even=even, painted=len(imgs),
                    in_between=len(all_i) - len(imgs), t=ts, steps=steps, biggest_step_share=evenness,
                    concept_distance=dist, destination_rank=rank, picture_change=change(imgs[0], imgs[-1]),
                    picture_path=sum(steps), labels=[Slots.label(frame_at(t)) for t in ts],
                    seconds_painting=round(painted_s, 1), seconds=round(time.time() - t0, 1))
        dump(os.path.join(d, 'slide.json'), info)
        rel = lambda f: os.path.relpath(os.path.join(d, f), HERE).replace(os.sep, '/')
        return dict(frames=[data_url(im) for im in all_i], labels=labels, painted=painted, gif=rel('slide.gif'),
                    mp4=rel('slide.mp4') if mp4 else None, t=[round(t, 3) for t in ts],
                    biggest_step_share=round(evenness, 2), even=even, concept_distance=round(dist, 3),
                    destination_rank=None if rank is None else round(rank, 3),
                    picture_change=round(info['picture_change'], 3), seconds=info['seconds'])

    def next(self, req):
        """A destination for one slot from the big list, by distance from where it rests."""
        if self.sl.unit is None:
            return dict(error='no word bank loaded')
        a = str(req.get('a', '')).strip()
        if not a:
            return dict(error='the slot is empty')
        with self.lock:
            return self.sl.pick(a, float(req.get('strange', 0.35)), avoid=req.get('avoid', []))


def handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype='application/json', code=200):
            if isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split('?')[0]
            if path in ('/', '/index.html'):
                with open(os.path.join(HERE, 'static', 'index.html'), 'rb') as f:
                    return self.send(f.read(), 'text/html; charset=utf-8')
            if path == '/api/palette':
                return self.send(json.dumps(dict(roles=ROLES, palette=PALETTE, size=app.size,
                                                 bank=len(app.sl.bank_words))))
            if path.startswith('/runs/'):
                full = os.path.normpath(os.path.join(HERE, path.lstrip('/')))
                if full.startswith(os.path.join(HERE, 'runs')) and os.path.isfile(full):
                    with open(full, 'rb') as f:
                        kind = {'.gif': 'image/gif', '.mp4': 'video/mp4'}.get(os.path.splitext(full)[1], 'image/jpeg')
                        return self.send(f.read(), kind)
            self.send('{}', code=404)

        def do_POST(self):
            n = int(self.headers.get('Content-Length', 0))
            req = json.loads(self.rfile.read(n) or b'{}')
            try:
                if self.path == '/api/paint':
                    return self.send(json.dumps(app.paint(req)))
                if self.path == '/api/slide':
                    return self.send(json.dumps(app.slide(req)))
                if self.path == '/api/next':
                    return self.send(json.dumps(app.next(req)))
            except Exception as e:                      # noqa: BLE001  show it on the page, keep serving
                import traceback
                traceback.print_exc()
                return self.send(json.dumps(dict(error=f'{type(e).__name__}: {e}')))
            self.send('{}', code=404)
    return H


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tiny', action='store_true')
    p.add_argument('--port', type=int, default=8044)
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--no-browser', action='store_true')
    p.add_argument('--batch', type=int, default=64, help='words read at once when building the bank')
    a = p.parse_args(argv)
    if a.tiny:
        import tiny
        br, size = tiny.bridge(), 64
    else:
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f'device: {dev}' + (f' ({torch.cuda.get_device_name(0)})' if dev == 'cuda' else '  <- no CUDA, very slow'))
        br, size = bridge.load(dev), a.size
    br.empty_tail()
    sl = Slots(br, cache=os.path.join(HERE, 'cache', 'tiny_states.npz' if a.tiny else 'states.npz'))
    if a.tiny:                                   # the tiny tokenizer has no real words: a stand-in list
        bank = sorted({w for p in PALETTE.values() for w in p} | {f'word{i}' for i in range(200)})
    else:
        bank = wordlist.load(br.tok)
    bank = [w for w in bank if not wordlist.Fence().blocked(w)]
    n = sl.load_bank(bank, cache=None if a.tiny else os.path.join(HERE, 'cache', 'bank.npz'), batch=a.batch)
    print(f'word bank: {n} words')
    app = Studio(sl, os.path.join(HERE, 'runs'), size)
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), handler(app))
    url = f'http://127.0.0.1:{a.port}'
    print(f'LooseQualia5 at {url}  (Ctrl+C to stop)')
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
