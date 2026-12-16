"""Gate each prompt and each round before aggregating throughput."""
import json
from pathlib import Path
from statistics import median
from run_cases import CASES
DIR=Path(__file__).resolve().parent/'results'
def tabulate(name,modes):
    rows=list(map(json.loads,(DIR/name).read_text().splitlines()))
    db={(r['case'],r['round'],r['mode']):r for r in rows}
    keys={(case,i,m) for case in CASES for i in range(1,4) for m in [0]+modes}
    if set(db)!=keys or len(rows)!=len(keys):raise ValueError('missing or repeated measurement')
    for m in modes:
        print(f'## 模式 {m}　{ {3:"依序展開 A、B",4:"自適應三節點",6:"同批展開 A、B"}[m]}\n')
        print('| 題目 | MLX | 樹狀 | 中位數比 | 單輪最低 | 分支 B 命中 | 每次推進 | 一致輪數 |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        base=[]; candidate=[]; passed=0
        for name in CASES:
            ref=[db[name,i,0] for i in range(1,4)]
            test=[db[name,i,m] for i in range(1,4)]
            if len({r['sha256'] for r in ref})!=1:raise ValueError('MLX baseline changed')
            same=[y['first_diff'] is None and x['sha256']==y['sha256'] and x['tokens']==y['tokens'] for x,y in zip(ref,test)]
            ratios=[y['tps']/x['tps'] for x,y in zip(ref,test)]
            passed+=sum(eq and ratio>=2 for eq,ratio in zip(same,ratios))
            a,b=[median(r['tps'] for r in rr) for rr in (ref,test)]
            forks=sum(t['forks'] for t in test)
            side=sum(t['side'] for t in test)
            step=sum(t['tokens']-1 for t in test)/sum(t['passes'] for t in test)
            print(f'| {name} | {a:.2f} | {b:.2f} | {b/a:.3f}× | {min(ratios):.3f}× | {side}/{forks} | {step:.2f} | {sum(same)}/3 |')
            base+=ref;candidate+=test
        total=lambda key:sum(x[key] for x in candidate)
        bt=sum(r['seconds'] for r in base);tt=total('seconds')
        print(f"\n合計 {total('tokens')} 個 token。基準 {bt:.2f} 秒，樹狀 {tt:.2f} 秒，整體 {bt/tt:.3f} 倍。18 輪中，同時達到兩倍與一致的有 {passed} 輪。\n")
        print(f"實際分叉 {total('forks')} 次，選到 B {total('side')} 次。共 {total('passes')} 次主模型運算，處理 {total('rows')} 個節點。每次平均 {(total('tokens')-18)/total('passes'):.2f} 個新 token。\n")
        print(f"若本次每次驗證耗時不變，達兩倍所需平均推進量為 {((total('tokens')-18)/total('passes'))*2*tt/bt:.2f}。這是依目前成本推算，並非換成更深的樹也有相同成本。\n")
print('# 樹狀解碼實測\n\n單位為 token/s。每題三輪，列出兩個速度中位數之比和同輪倍數的最低值。每種模式只對照同一批次測得的 MLX。分支命中只計入實際保留 B 歷史的輪次。\n')
tabulate('bench.jsonl',[4,3])
if (DIR/'pair.jsonl').exists():tabulate('pair.jsonl',[6])
