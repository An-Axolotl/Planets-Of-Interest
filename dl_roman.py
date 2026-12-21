import json, os
from astroquery.mast import Observations
sel = json.load(open('work/roman_pick.json'))
for k, L in sel.items():
    os.makedirs(f'l2/{k}', exist_ok=True)
    p = Observations.get_product_list([str(x['obsid']) for x in L])
    p = p[[str(f).endswith('_cal.asdf') for f in p['productFilename']]]
    print(k, len(p), sum(p['size']) / 1e9, 'GB', flush=True)
    m = Observations.download_products(p, download_dir=f'l2/{k}', flat=True)
    print(m['Local Path', 'Status'], flush=True)
