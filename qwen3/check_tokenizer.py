"""Differential test of the native single-turn chat tokenizer."""
import os,sys,subprocess
from pathlib import Path
os.environ['TOKENIZERS_PARALLELISM']='false'
from transformers import AutoTokenizer
from prompts import cases
root=Path(__file__).resolve().parent
tok=AutoTokenizer.from_pretrained(sys.argv[1])
texts=list(cases.values())+['', '  \t\nfoo   bar\n', '台灣研究🧪，Cafe\u0301', "I've got 99 problems!", '1+2=3','\r\n\nÉ ß ٥௩','😀👋🏽𠀀','\n\n Test','A'*300,' ' * 130, (root/'long_prompt.txt').read_text().rstrip()]
for s in texts:
    r=subprocess.check_output([root/'dual',sys.argv[1],'unused','0','2',s],text=True)
    ids=list(map(int,r.split()))
    ref=tok.apply_chat_template([dict(role='user',content=s)],add_generation_prompt=True,enable_thinking=False)
    if ids!=ref:
        raise RuntimeError(f'{s[:30]!r} {len(ids)} vs {len(ref)} {ids[:30]} vs {ref[:30]}')
    print(len(ids),'MATCH')
