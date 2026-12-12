"""python3 summarize.py default.csv fast.csv > summary.csv"""
import csv
import sys
import math
from collections import defaultdict


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    result = defaultdict(dict)
    for r in rows:
        if r['group'] != 'grid':
            continue
        arg = r['input']
        group = result[r['bits'], r['op']]
        if arg in group:
            raise ValueError('duplicate input')
        group[arg] = r
    if len(result) != 8 or any(len(g) != 4096 for g in result.values()):
        raise ValueError('incomplete grid')
    return result


baseline, fast = map(read, sys.argv[1:])
w = csv.writer(sys.stdout, lineterminator='\n')
w.writerow(['bits', 'op', 'api', 'mode', 'count', 'changed_from_default', 'correctly_rounded',
            'max_steps', 'max_absolute_ulps', 'input_at_max_ulps', 'output_at_max_ulps',
            'max_absolute_error', 'input_at_max_absolute_error'])
for key, base in baseline.items():
    for api in ['opencl', 'cuda']:
        for mode, rows in [('default', base), ('fast', fast[key])]:
            if rows.keys() != base.keys():
                raise ValueError('different grids')
            changed = sum(r[api] != base[x][api] for x,r in rows.items())
            matches = sum(r[api] == r['nearest'] for r in rows.values())
            steps = max(int(r[api+'_steps']) for r in rows.values())
            worst = max(rows.values(), key=lambda r: float(r[api+'_ulps']))
            def absolute_error(row):
                return math.ldexp(float(row[api+'_ulps']), int(row['unit_exp2']))
            abs_worst = max(rows.values(), key=absolute_error)
            w.writerow([*key, api, mode, len(rows), changed, matches, steps,
                        worst[api+'_ulps'], worst['input'], worst[api], absolute_error(abs_worst), abs_worst['input']])
