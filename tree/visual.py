"""Local, offline browser for one recorded generation."""
import json
from pathlib import Path
import os
os.environ['TRANSFORMERS_VERBOSITY']='error'
from transformers import AutoTokenizer
root=Path(__file__).resolve().parent/'results'
tok=AutoTokenizer.from_pretrained(os.getenv('TARGET') or str(next((Path.home()/'.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots').glob('*/model.safetensors')).parent))
nodes=json.loads((root/'nodes.json').read_text())
hardware=json.loads((root/'hardware.json').read_text())
assert hardware['ane_count']==2*len(nodes)
grow=next(v for k,v in hardware['gpu'].items() if k.startswith('grow '))
def label(ids):
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    mapping={v:k for k,v in bytes_to_unicode().items()}
    data=bytes(mapping[x] for s in tok.convert_ids_to_tokens(ids) for x in s)
    return data.decode('utf8','backslashreplace')
prefix=[nodes[0]['tokens'][0]]
for i,t in enumerate(nodes):
    assert t['tokens'][0]==prefix[-1]
    t['context']=label(prefix)
    t['labels']=[label([x]) for x in t['tokens']]
    t['extra']=label([t['accepted'][-1]])
    after=label(prefix+t['accepted'])
    before=t['context']
    common=0
    while common<min(len(before),len(after)) and before[common]==after[common]:common+=1
    t['context']=after[:common]
    t['suffix']=after[common:]
    prefix+=t['accepted']
    intervals=hardware['ane_ns'][i*2:i*2+2]
    t['us']=[round((b-a)/1000) for a,b in intervals]
    t['concurrent']=[round(sum(max(0,min(b,d)-max(a,c)) for c,d in grow['gpu_ns'])/1000) for a,b in intervals]
html="""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>彩虹題｜M5 樹狀解碼實錄</title>
<style>
*{box-sizing:border-box}body{background:#f6f6f0;color:#172e30;font:16px/1.65 system-ui;margin:3em auto;max-width:820px;padding:0 1em}
h1{font-size:clamp(23px,4vw,34px);line-height:1.3;margin:8px 0}header{font-size:12px;letter-spacing:.14em;font-weight:650;color:#146456}
button{font:inherit;background:white;color:inherit;border:1px solid #bbc9c7;padding:6px 13px;border-radius:8px;cursor:pointer}button:disabled{opacity:.4}
nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}input{flex:1;min-width:70px;accent-color:#147359}
article{margin:1em 0;background:white;border-radius:15px;padding:clamp(10px,3vw,24px)}
.top{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
small{display:block;font-size:12px}#tree{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;align-items:center;margin:20px 0}
.box{padding:10px 4px;text-align:center;background:#eef1ef;color:#435759;border-radius:9px;overflow-wrap:anywhere}
.keep{background:#d8f6e6;color:#08553d;box-shadow:inset 0 0 0 2px #178065}
#tree b{font-size:clamp(16px,3vw,22px);white-space:pre-wrap}
.box:first-child{grid-row:span 2;background:#173b41;color:white;box-shadow:none}
mark{background:#d8f6e6;color:#08553d;font-weight:bold}#ctx{border-left:3px solid #146456;padding-left:12px;white-space:pre-wrap}
footer{font-size:14px;color:#456062}code{font:13px monospace}
</style>
<header>APPLE M5　·　QWEN3 8B　·　2026.12.16</header>
<h1>當第二條路徑猜對了</h1>
<p>「用三句話說明為什麼雨後有時會出現彩虹。」</p>
<nav><button id="prev">上一棵</button><input id="step" type="range" min="1" max="31" value="15" aria-label="樹編號"><button id="next">下一棵</button><button id="alt">跳到 B 命中</button></nav>
<article aria-live="polite"><div class="top"><strong id="count"></strong><span id="status"></span></div>
<div id="tree"></div><p id="ctx"></p><small id="hw"></small></article>
<footer>由左向右讀。每列是一條候選路徑，綠色表示 8B 接受並保留的節點。畫面下方標亮的文字含 8B 最後補上的一個 token。第一層標示候選分數的來源，第二層由 ANE 和 GPU 共同評分。未湊成完整中文字的 token 以十六進位位元組顯示。µs 為微秒。這是一次實際生成的硬體追蹤，另行量測速度。</footer>
<script>
const rows=DATA;
const $=id=>document.getElementById(id);
function show(i){
 const r=rows[i-1];$('step').value=i;$('prev').disabled=i===1;$('next').disabled=i===rows.length;
 $('count').textContent='第 '+i+' / '+rows.length+' 棵樹';
 $('status').textContent=(r.path.length===1?'兩條都未命中':r.path[1]===1?'選中 A':'選中 B')+' · 輸出 '+r.accepted.length+' tokens';
 $('tree').replaceChildren();
 r.tokens.forEach((id,j)=>{
 const el=document.createElement('div');el.className='box'+(r.path.includes(j)?' keep':'');
 const a=document.createElement('small'),b=document.createElement('b'),c=document.createElement('small');
 a.textContent=['已確認','A · '+(r.ane&1?'ANE':'GPU'),'A 的延伸','B · '+(r.ane&2?'ANE':'GPU'),'B 的延伸'][j];
 b.textContent=r.labels[j].replaceAll(' ','␣').replaceAll('\\n','↵'); c.textContent='#'+id;el.append(a,b,c);$('tree').append(el);
 });
 const m=document.createElement('mark');m.textContent=r.suffix;$('ctx').replaceChildren(r.context,m);
 $('hw').textContent='兩次 ANE 計算用時 '+r.us.join('、')+' µs，與草稿 GPU 重疊 '+r.concurrent.join('、')+' µs。';
}
$('step').oninput=e=>show(+e.target.value);
$('prev').onclick=()=>show(+$('step').value-1);$('next').onclick=()=>show(+$('step').value+1);
$('alt').onclick=()=>show(rows.findIndex((r,k)=>k>=+$('step').value&&r.path[1]===3)+1||rows.findIndex(r=>r.path[1]===3)+1);show(15)
</script></html>"""
(root/'branches.html').write_text(html.replace('DATA',json.dumps(nodes,ensure_ascii=False).replace('</','<\\/')))
