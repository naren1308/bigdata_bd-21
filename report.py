"""Produce a readable table from a completed pilot."""
import json
from pathlib import Path
from statistics import mean
import sys

root = Path(sys.argv[1])
data = json.loads((root/'report.json').read_text())
assert 'E3-8' in data
lines = ['# NSL-KDD local pilot', '',
         f"Model {data['parameters']['model']} · {data['parameters']['rows']} test records · {data['parameters']['runs']} seeds per varied condition",
         '', f"Reference accuracy {data['performance']['accuracy']:.2%}, attack recall {data['performance']['1']['recall']:.2%}.",
         '', 'Each row averages paired runs on identical records. Rule overlap compares the sets of varying dimensions in the nearest boxes.',
         '', '| Condition | Jaccard 5 | Jaccard 10 | Rule overlap | Rule coverage |',
         '|---|---:|---:|---:|---:|']
for key,row in data.items():
    if not key.startswith('E'):
        continue
    five,ten = [mean(pair[0] for pair in row['pairs'][k]) for k in ('5','10')]
    lines.append(f"| {key} | {five:.3f} | {ten:.3f} | {mean(row['rule_pairs']):.3f} | {row['coverage']:.1%} |")
lines.extend(['','E0 repeats the same inputs. E1 varies background size and seed. E2 samples backgrounds from hash bucket zero. E3 retrains on that bucket with a fixed background. The suffix gives background size for E1 and partition count for E2 and E3.',
              '', 'These are exploratory scikit-learn measurements. Each E3 run uses one partition. The four clusters are provisional.'])
(root/'summary.md').write_text(chr(10).join(lines),encoding='utf8')
