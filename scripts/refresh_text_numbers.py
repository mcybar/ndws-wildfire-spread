"""Refresh paper text numbers from committed evidence without reading raw data.

JSON pointers and formatting live in reports/text_numbers.json. Calculated
contrasts below use the exact retained reader excerpts in text_evidence.json.
Entries with artifact=null are historical quotations, not recomputed results.
"""
import argparse
import json
from pathlib import Path


def pointer(doc, path):
    """Read an RFC 6901 pointer, including keys containing slashes."""
    for part in path.removeprefix('/').split('/'):
        key = part.replace('~1', '/').replace('~0', '~')
        doc = doc[int(key)] if isinstance(doc, list) else doc[key]
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args()
    root = args.root
    path = root/'reports/text_numbers.json'
    doc = json.loads(path.read_text())
    sources = {}

    def source(name):
        if name not in sources:
            sources[name] = json.loads((root/name).read_text())
        return sources[name]

    evidence = source('reports/text_evidence.json')
    cap = source('analysis/cap_read.json')
    sec = source('analysis/sector_read.json')
    rows = source('reports/spread/val_rows.json')
    mean = lambda values: sum(values)/len(values)
    shifted = evidence['shift_probe']
    ext = evidence['ext_r5']
    mndws = evidence['mndws']
    # TSV column 4 is the historical full-validation AP; column 3 is confirm.
    old_ap = {line.split('\t')[0]: float(line.split('\t')[3])
              for line in (root/'climb/results.tsv').read_text().splitlines()}
    resnet_pairs = [('r34_imnet_x2', 'base'),
                    ('r34_imnet_x2_s1', 'base_s1'),
                    ('r34_imnet_x2_s2', 'base_s2')]
    values = {
        'shift.crop': mean([v['4,0']-v['0,0'] for k, v in shifted.items()
                            if k.startswith('cr_A_s')]),
        'na.test': 100*evidence['ext_copies']['test_copies']/evidence['ext_copies']['test_tiles'],
        'na.loc': 100*evidence['ext_locations']['overlap_ndws_valtest']/evidence['ext_locations']['n_ext'],
        'na.d': mean([a-b for a, b in zip(ext['R5npx'], ext['R5np'])]),
        'var.train': mean(evidence['r5_train_band']['selected_train']),
        'var.dev': mean([rows['R5'][f's{s}']['centre']['confirm']['band_ap'] for s in range(5)]),
        'neg.d3': mean([cap['d3'][s]['confirm']-cap['ctl'][s]['confirm'] for s in cap['d3']]),
        'neg.resnet': mean([old_ap[a]-old_ap[b] for a, b in resnet_pairs]),
        'neg.sec.top1': sec['rule']['top1_gain'],
        'neg.sec.ap': sec['rule']['band_diff'],
    }
    for key, field in [('mn.loc', 'location_match_valtest'), ('mn.all', 'n'),
                       ('mn.fire', 'same_fire_dropped'), ('mn.kept', 'kept')]:
        values[key] = sum(mndws[s][field] for s in ('train', 'eval', 'test'))

    decisions = (root/'docs/DECISIONS.md').read_text()
    for key, record in doc.items():
        if record['artifact'] is None:
            continue
        if 'find' in record:
            if record['find'] not in decisions or record['text'] not in record['find']:
                raise ValueError(f'{key}: retained rule or noise statement changed')
        else:
            value = (pointer(source(record['artifact']), record['pointer'])
                     if 'pointer' in record else values[key])
            value *= record.get('scale', 1)
            spec = record['fmt']
            text = f'{value:,.0f}' if spec == 'int,' else format(value, spec)
            record['text'] = (text+record.get('suffix', '')).replace('-', '−')
        record['refresh'] = 'python -m scripts.refresh_text_numbers'
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
