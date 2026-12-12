"""Plot separate engine totals. No timestamps or elapsed time can be inferred.

python3 plot_activity.py                       # illustrative three-kernel example
python3 plot_activity.py engines.csv           # ncu --csv --page raw
python3 plot_activity.py probe_activity.csv   # selected columns from this article
"""
import csv
import sys
import matplotlib.pyplot as plt

metrics = [
    'sm__pipe_alu_cycles_active.avg',
    'sm__pipe_fma_cycles_active.avg',
    'sm__pipe_tensor_op_hmma_cycles_active.avg',
    'dram__cycles_active.avg',
    'lts__cycles_active.avg',
]
names = ['ALU', 'FMA', 'HMMA', 'DRAM', 'L2']
labels = ['kernel A', 'kernel B', 'kernel C']
values = [[800, 200, 0, 300, 150], [400, 600, 900, 500, 200], [300, 100, 0, 800, 100]]
title = 'Illustrative active cycles'
if len(sys.argv) > 1:
    with open(sys.argv[1]) as src:
        rows = [r for r in csv.DictReader(s for s in src if not s.startswith('=='))
                if r['Kernel Name']]
    labels = [r['Kernel Name'].split('(')[0] for r in rows]
    values = [[float(r[k].replace(',', '')) for k in metrics] for r in rows]
    title = 'Active cycles per instance (ncu avg)'

fig, axes = plt.subplots(1, 5, figsize=(10, 1.2 + .52*len(labels)), layout='constrained')
for j, ax in enumerate(axes):
    column = [row[j] for row in values]
    bars = ax.barh(labels, column, color='#20659b', height=.55)
    ax.invert_yaxis()
    ax.set_title(names[j], loc='left')
    ax.set_xlim(0, 1.65 * (max(column) or 1))
    ax.bar_label(bars, labels=[f'{x:g}' for x in column], padding=3)
    ax.tick_params(length=0, labelleft=(j == 0), bottom=False, labelbottom=False)
    ax.spines[:].set_visible(False)
    ax.axvline(0, color='#425867', lw=1)
fig.suptitle(title + '  /  Independent scale per column')
fig.savefig('activity.svg')
