"""Make the shop's studio pictures.

For every product in the shop that has none yet: take the existing cut-out
(v2/<name>-1200.webp) or, for new products, the supplier photo; remove the
background; stand the product on a common floor line with a soft reflection;
and write v2/<handle>-s400.webp, -s800 and -s1200 (transparent, 4:5).

studio.json lists the finished handles. The website reads it at build time and
keeps using the plain picture for anything not listed.

overrides.json: "recut" are old cut-outs that lost part of a white box and are
cut again; "needs_photo" are skipped until a better photo is supplied. To redo
a product, remove its handle from studio.json and run the workflow.
"""
import io, json, os, subprocess, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import numpy as np
from PIL import Image
from studio import clean, place, solid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, 'v2')
RAW = 'https://raw.githubusercontent.com/iambazzy/valleyfragimages/main/v2/'
SHOP = 'https://cdn.shopify.com/s/files/1/0758/9812/6654/files/'
API = 'https://api.valleyfragrances.com/img/v2/'
SIZES = ((400, 72), (800, 66), (1200, 66))
BUDGET = float(os.environ.get('MINUTES', '300')) * 60
_net = None


def get(url):
    for i in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=40).read()
        except Exception:
            if i == 2: raise
            time.sleep(2 + 3 * i)


def source(handle, ref):
    """Where to read from. Understands full URLs and the site's short form."""
    if ref.startswith('~'): return SHOP + ref[1:]
    if ref.startswith(API): return RAW + ref[len(API):].replace('-300.webp', '-1200.webp').replace('-800.webp', '-1200.webp')
    if '://' in ref: return ref
    if ref == '-': return None
    return RAW + (ref.replace('^', '') or handle) + '-1200.webp'


def cut(rgb):
    global _net
    from rembg import new_session, remove
    _net = _net or new_session('isnet-general-use')
    m = np.array(remove(Image.fromarray(rgb[..., ::-1]), session=_net, only_mask=True))
    return np.dstack([rgb, m])


def make(job):
    handle, ref, recut = job
    cv2.setNumThreads(1)
    url = source(handle, ref)
    if not url: return handle, 'no picture'
    if '/files/' in url and 'width=' not in url: url += ('&' if '?' in url else '?') + 'width=1400'
    raw = get(url)
    a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None: a = cv2.cvtColor(np.array(Image.open(io.BytesIO(raw)).convert('RGBA')), cv2.COLOR_RGBA2BGRA)
    if a.ndim == 2: a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    if a.shape[2] == 4 and (a[..., 3] < 20).mean() > .05 and not recut:
        inner = cv2.erode((a[..., 3] > 40).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        if ((a[..., 3] < 235) & inner).sum() > .1 * max(1, inner.sum()): a = solid(a)
    else:
        if a.shape[2] == 4:
            k = a[..., 3:] / 255.
            a = (a[..., :3] * k + 255 * (1 - k)).astype(np.uint8)
        a = a[..., :3]
        s = 1400 / max(a.shape[:2])
        if s < 1: a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        a = solid(cut(np.ascontiguousarray(a)))
    o = clean(a)
    if o is None or min(o.shape[:2]) < 60: return handle, 'cut-out failed'
    for w, q in SIZES:
        im = Image.fromarray(cv2.cvtColor(place(o, w, w * 5 // 4), cv2.COLOR_BGRA2RGBA))
        im.save(os.path.join(V2, f'{handle}-s{w}.webp'), 'WEBP', quality=q, alpha_quality=60, method=6)
    return handle, None


def git(*a): subprocess.run(['git', *a], cwd=ROOT, check=True)


def save(done, msg):
    with open(os.path.join(ROOT, 'studio.json'), 'w') as f: json.dump(sorted(done), f, indent=0)
    git('add', '--sparse', 'studio.json', 'v2')
    if subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=ROOT).returncode == 0: return
    git('commit', '-q', '-m', msg)
    git('pull', '-q', '--rebase', '-X', 'theirs', 'origin', 'main')
    git('push', '-q', 'origin', 'HEAD:main')


if __name__ == '__main__':
    t0 = time.time()
    os.makedirs(V2, exist_ok=True)
    p = os.path.join(ROOT, 'studio.json')
    done = set(json.load(open(p))) if os.path.exists(p) else set()
    ov = json.load(open(os.path.join(ROOT, 'studio', 'overrides.json')))
    index = json.loads(get('https://valleyfragrances.com/search-index.json'))
    skip, recut = set(ov['needs_photo']), set(ov['recut'])
    todo = [(r['h'], str(r.get('i') or ''), r['h'] in recut) for r in index if r['h'] not in done and r['h'] not in skip]
    print(len(index), 'products,', len(done), 'done,', len(todo), 'to do', flush=True)
    failed, n = {}, 0
    with ProcessPoolExecutor(os.cpu_count() or 2) as ex:
        fs = {ex.submit(make, j): j[0] for j in todo}
        for f in as_completed(fs):
            try: h, err = f.result()
            except Exception as e: h, err = fs[f], repr(e)[:160]
            if err: failed[h] = err
            else:
                done.add(h); n += 1
                if n % 400 == 0:
                    save(done, f'studio pictures: {len(done)}')
                    print(n, round(time.time() - t0), 's', flush=True)
            if time.time() - t0 > BUDGET:
                ex.shutdown(wait=False, cancel_futures=True); break
    save(done, f'studio pictures: {len(done)}')
    print('made', n, 'failed', len(failed))
    for h, e in failed.items(): print('  ', h, e)
