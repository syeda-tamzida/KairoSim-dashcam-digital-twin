"""Download a random sample of Argoverse 2 motion-forecasting validation scenarios (parquet + map json)
from the public bucket, without credentials. Usage: python fetch.py <out dir> <n scenarios> [seed]"""
import sys, os, random, re, urllib.request, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

HOST = 'https://s3.amazonaws.com/argoverse'
PREFIX = 'datasets/av2/motion-forecasting/val/'
NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'


def list_scenarios():
    ids, token = [], None
    while True:
        q = f'?list-type=2&prefix={PREFIX}&delimiter=/&max-keys=1000' + (f'&continuation-token={urllib.parse.quote(token)}' if token else '')
        root = ET.fromstring(urllib.request.urlopen(HOST + q, timeout=60).read())
        ids += [p.find(NS + 'Prefix').text.split('/')[-2] for p in root.iter(NS + 'CommonPrefixes')]
        t = root.find(NS + 'NextContinuationToken')
        if t is None:
            return ids
        token = t.text


def fetch(sid, out):
    d = os.path.join(out, sid); os.makedirs(d, exist_ok=True)
    for name in (f'scenario_{sid}.parquet', f'log_map_archive_{sid}.json'):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            urllib.request.urlretrieve(f'{HOST}/{PREFIX}{sid}/{name}', p)


if __name__ == '__main__':
    import urllib.parse
    out, n = sys.argv[1], int(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    ids = list_scenarios(); print(len(ids), 'scenarios in val')
    random.Random(seed).shuffle(ids)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda s: fetch(s, out), ids[:n]))
    print('fetched', n)
