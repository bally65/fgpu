"""Aggregate all trials. Reject missing pairs, unstable outputs, or SHA disagreements."""
import json
from pathlib import Path
from statistics import median
from collections import defaultdict

folder=Path(__file__).resolve().parent/'results'
def load(name):
    records=defaultdict(lambda:defaultdict(list))
    for l in (folder/name).read_text().splitlines():
        d=json.loads(l)
        records[d['case']][d['mode']].append(d)
    for case,modes in records.items():
        for name,rows in modes.items():
            assert sorted(r['round'] for r in rows)==[1,2,3],(case,name)
            assert len({r['sha256'] for r in modes['base']})==1
            for r in rows:
                assert (r['first_diff'] is None)==(r['sha256']==modes['base'][0]['sha256'])
                assert abs(r['tokens']/r['seconds']-r['tps'])<1.e-6
    return records

def summarize(filename):
    data=load(filename)
    print('##',filename+'\n')
    print('| 題目 | 執行模式 | 中位 tok/s | 相對 MLX | 三輪最低倍數 | 與基準一致 | 每次驗證推進 token |')
    print('|---|---|---:|---:|---:|---:|---:|')
    times=defaultdict(float)
    tokens=defaultdict(int)
    for case,modes in data.items():
        ref=modes['base']
        base=median(x['tps'] for x in ref)
        for mode,rows in modes.items():
            tps=median(x['tps'] for x in rows)
            same=sum(r['first_diff'] is None for r in rows)
            step=median((x['tokens']-1)/x['steps'] for x in rows) if mode!='base' else 1
            ratios=[r['tps']/b['tps'] for r,b in zip(rows,ref)]
            times[mode]+=sum(r['seconds'] for r in rows)
            tokens[mode]+=sum(r['tokens'] for r in rows)
            print(f'| {case} | {mode} | {tps:.2f} | {tps/base:.3f} | {min(ratios):.3f} | {same}/3 | {step:.2f} |')
    print()
    for m,t in times.items():
        print(f'- {m} 合計 {tokens[m]} tokens，{t:.3f} 秒，{tokens[m]/t:.2f} tok/s，相對同組 MLX {times["base"]/t:.3f} 倍')
    print()

print('# M5 並行實驗\n')
print('每題三輪交替。中位速度的比值與三輪逐對比較的最低倍數分開呈現。詳見 [試驗設計](../README.md)。\n')
for key in ('dfane','dfserial','head-trace'):
    d=json.loads((folder/(key+'.json')).read_text())
    print(f'- {key} 有 {d["intersections"]}/{d["ane_predictions"]} 次 ANE 預測與同程序 GPU 重疊。ANE 預測總計 {d["ane_ms"]:.3f} ms，重疊 {d["overlap_ms"]:.3f} ms。')
print()
for f in ('bench.jsonl','ablation.jsonl','head.jsonl'):
    if (folder/f).exists(): summarize(f)
