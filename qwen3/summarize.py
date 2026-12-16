"""Report all tested settings, including regressions and different answers."""
import json,statistics
from pathlib import Path
from collections import defaultdict

groups=defaultdict(list)
for line in (Path(__file__).resolve().parents[1]/'results/race.jsonl').read_text().splitlines():
    row=json.loads(line)
    groups[(row['case'],row['k'])].append(row)
print('| 題目 | k | 輸出 token | 中位 tok/s | 速度比 | 對 MLX 逐字一致 |')
print('|---|---:|---:|---:|---:|---|')
for (name,k),rows in groups.items():
    assert sorted(r['round'] for r in rows)==[1,2,3]
    assert len({r['sha256'] for r in rows})==1
    assert all(r['match_fgpu'] for r in rows) if k is not None else all(r['match_mlx'] for r in rows)
    base=statistics.median(x['tps'] for x in groups[name,None])
    rate=statistics.median(x['tps'] for x in rows)
    same=all(x['match_mlx'] for x in rows)
    ratio=f'{rate/base:.2f}×' if same else '不列入'
    print(f"| {name} | {k if k is not None else 'MLX'} | {rows[0]['n']} | {rate:.2f} | {ratio} | {'是' if same else '否'} |")
