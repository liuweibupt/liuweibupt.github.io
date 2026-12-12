"""Summarize one or more CPU/GPU timing CSVs, or extract selected ncu metrics.

python3 summarize.py cpu_results.csv gpu_results.csv gpu_segments.csv
python3 summarize.py --ncu sections.csv profile-{1,2,3}.csv > ncu_results.csv
"""
from collections import defaultdict
import csv
from pathlib import Path
import re
from statistics import median, quantiles
import sys


def timings(path):
    groups = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            group = int(row['working_set_kib']), int(row.get('chains', 1)), int(row.get('segment', 1))
            groups[group].append(row)
    print(path.name, '(KiB, chains, segment)  samples  median [Q1, Q3]')
    for group, rows in sorted(groups.items()):
        if 'hops' in rows[0]:
            values = [int(r['elapsed_ns']) / int(r['hops']) for r in rows]
            unit = 'ns/hop'
            if all(r['cycles_user'] and r['instructions_user'] for r in rows):
                ipc = median(int(r['instructions_user']) / int(r['cycles_user']) for r in rows)
                cycles = median(int(r['cycles_user']) / int(r['hops']) for r in rows)
                unit += f'  {cycles:.2f} cycles/hop  IPC {ipc:.6f}'
        else:
            values = [int(r['cycles']) / int(r['loads']) for r in rows]
            unit = 'cycles/load'
        lo, mid, hi = quantiles(values, method='inclusive')
        print(f'{str(group):17} {len(values):3}  {mid:.3f} [{lo:.3f}, {hi:.3f}] {unit}')


def counters(sections, *raw):
    # ncu 2025.4.1. Omit process, host and device identifiers.
    metrics = ['smsp__inst_executed_op_global_ld.sum', 'smsp__cycles_active.sum',
               'smsp__issue_active.sum', 'smsp__warps_issue_stalled_long_scoreboard.sum',
               'lts__t_sectors_srcunit_tex_op_read.sum', 'lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum']
    selected = {'No Eligible': 'no_eligible_pct', 'DRAM Throughput': 'dram_throughput_pct',
                'Warp Cycles Per Issued Instruction': 'warp_cycles_per_issue'}

    def rows(path):
        with path.open() as f:
            for row in csv.DictReader(line for line in f if line.startswith('"')):
                match = re.search(r'chase<(\d+)>', row['Kernel Name'])
                if match:
                    yield int(match[1]), row

    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['report', 'chains', *selected.values(), *metrics])
    table = defaultdict(dict)
    for chains, row in rows(sections):
        if row['Metric Name'] in selected:
            table[chains][row['Metric Name']] = row['Metric Value']
    for chains, data in sorted(table.items()):
        writer.writerow(['sections', chains, *(data[m] for m in selected), *[''] * len(metrics)])
    for run, path in enumerate(raw, 1):
        for chains, row in rows(path):
            writer.writerow([f'raw-{run}', chains, *[''] * len(selected), *(int(row[m]) for m in metrics)])


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == '--ncu':
        counters(*map(Path, sys.argv[2:]))
    else:
        for filename in sys.argv[1:]:
            timings(Path(filename))
