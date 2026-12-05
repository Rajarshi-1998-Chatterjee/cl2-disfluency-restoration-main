"""Write the data files behind the interpretability figures from the tables in interp/.

    python3 interp_figure_data.py [path/to/interp]
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INTERP = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / 'interp'


def rows(name):
    with open(INTERP / name, newline='') as handle:
        return list(csv.DictReader(handle))


def write(name, header, lines):
    (HERE / name).write_text('\n'.join([header] + lines) + '\n')


# residual patching, denoising: reparandum (R) and restart (S) positions
write('patching.dat', 'layer R S', [f"{r['']} {float(r['R']):.3f} {float(r['S']):.3f}"
                                    for r in rows('q1_interp_outputs/resid_patching_denoise.csv')])

# cumulative head ablation against random heads
write('ablation.dat', 'i k top random', [
    f"{i} {r['k heads']} {float(r['top: gap destroyed']):.3f} {max(float(r['random: gap destroyed']), 0):.3f}"
    for i, r in enumerate(rows('q1_interp_outputs/ablation.csv'))])

# linear probes by layer on the tagger tasks
table = {(r['task'], r['encoder']): r for r in rows('interp_outputs_q4b/part3_probe_by_layer.csv')}
layers = [0, 2, 4, 6, 8, 9, 10, 11, 12]
columns = [(task, encoder) for task in ('REPETITION', 'REPAIR', 'FALSE_START') for encoder in ('tagger', 'base')]
write('probes.dat', 'layer ' + ' '.join(f"{t.replace('_', '')}{e}" for t, e in columns),
      [f'{l} ' + ' '.join(f"{float(table[('tagger: ' + t, e)][f'L{l}']):.3f}" for t, e in columns) for l in layers])

# linear CKA between encoders on verbatim text
with open(INTERP / 'interp_outputs_q4/cka.csv', newline='') as handle:
    cka = {r[1]: r[2:] for r in csv.reader(handle) if r[0] == 'verbatim'}
write('cka.dat', 'layer basetagger baserestorer taggerrestorer', [
    f"{l} " + ' '.join(f"{float(cka[pair][l]):.3f}" for pair in
                       ('base vs tagger', 'base vs restorer', 'tagger vs restorer'))
    for l in range(13)])
