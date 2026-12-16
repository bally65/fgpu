"""Render actual Instruments timestamps, no sampling or synthetic time bars."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent/'results'
d=[json.loads((root/(s+'.json')).read_text()) for s in ('dfane','dfserial')]
assert d[0]['ane_predictions']==d[1]['ane_predictions']
html="""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>M5 · ANE 與 GPU 硬體時間軸</title>
<style>
body{font:16px/1.6 system-ui;margin:3em auto;padding:0 1em;max-width:900px;color:#172a3b;background:#f5f7fa}
h1{font-size:clamp(22px,4vw,34px);line-height:1.35}h2{font-size:18px;margin:0}section{background:white;border:1px solid #dce3eb;border-radius:16px;padding:1.25em;margin:1em 0}small,footer{color:#50667b}input{width:100%;accent-color:#116a69}
.lane{display:grid;grid-template-columns:46px 1fr;align-items:center;margin:.55em 0}
.track{height:22px;position:relative;background:#edf1f6;border-radius:4px;overflow:hidden}
.mark{position:absolute;height:100%;background:#215dab}
.ane .mark{background:#067360}
.ticks{margin-left:46px;display:flex;justify-content:space-between;font-size:12px;color:#50667b}
strong{font-variant-numeric:tabular-nums}p{margin:.4em 0}
</style>
<small>APPLE M5　/　QWEN3 8B　/　2026-12-16</small>
<h1>GPU 算後段時，ANE 能先算草稿投影嗎？</h1>
<p>在同一道彩虹成因題，兩次獨立的 Instruments 記錄都以該次 ANE 預測起點為 0。藍色是 GPU 計算，綠色是 ANE 預測。拖動滑桿可逐次核對。</p>
<label for="step">第 <strong id="index"></strong> 次預測</label><input id="step" type="range" min="1" value="2">
<div id="cards" aria-live="polite"></div>
<footer>每個視窗顯示 10 ms，兩列使用相同刻度。重疊量依完整區間計算，排除模型載入及其他程序的 GPU 事件。重疊比例衡量硬體並行，無法單獨推算整體生成速度。<p><a href="dfane.json">並行原始區間</a>　<a href="dfserial.json">串行原始區間</a></p></footer>
<script>
const data=DATA;
const step=document.getElementById('step');
step.max=data[0].ane_predictions;
function render(){
 const i=Number(step.value)-1;
 document.getElementById('index').textContent=step.value+' / '+step.max;
 document.getElementById('cards').innerHTML=data.map((d,j)=>{
 const [a,b]=d.ane_ns[i], min=a-4e6,max=a+6e6;
 function track(name,ranges){
  const marks=ranges.filter(([s,e])=>s<max&&e>min).map(([s,e])=>'<span class="mark" style="left:'+((Math.max(s,min)-min)/1e5)+'%;width:'+((Math.min(e,max)-Math.max(s,min))/1e5)+'%"></span>').join('');
  return '<div class="lane '+name.toLowerCase()+'">'+name+'<div class="track">'+marks+'</div></div>'
 }
 return '<section><h2>'+(j?'串行對照':'並行')+'　'+d.intersections+' / '+d.ane_predictions+' 次重疊</h2><p>整段 ANE 工作共 '+d.ane_ms.toFixed(3)+' ms，其中 '+d.overlap_ms.toFixed(3)+' ms 和 GPU 重疊。</p>'+track('GPU',d.gpu_union_ns)+track('ANE',d.ane_ns)+'<div class="ticks"><span>−4</span><span>−2</span><span>0</span><span>2</span><span>4</span><span>6 ms</span></div><small>本次 ANE 耗時 '+((b-a)/1e6).toFixed(3)+' ms　重疊 '+(d.overlap_ns[i]/1e6).toFixed(3)+' ms</small></section>'
 }).join('');
}
step.oninput=render;render();
</script></html>"""
(root/'timeline.html').write_text(html.replace('DATA',json.dumps(d)))
