"""Build a static interactive demonstration from actual engine output."""
import json
from pathlib import Path
from evidence_rag import Corpus, evaluate
from evidence_rag.index import write_index, read_index
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
corpus = Corpus.from_directory(ROOT / "demo_corpus")
questions = [
    ("How is round-trip battery efficiency defined?", "energy.md"),
    ("What evidence is required for a control system change?", "controls.md"),
    ("What does an error budget quantify?", "reliability.md"),
    ("How should schema drift checks work?", "dataquality.md"),
    ("What belongs in an auditable risk register?", "risk.md"),
    ("What does reciprocal rank fusion do?", "retrieval.md"),
    ("xylophonicszz unknownwordzz", None),
]
with TemporaryDirectory() as d:
    index = Path(d)/"demo.sqlite"
    write_index(corpus, index)
    corpus = read_index(index)
    cases = [{"question": q, "result": corpus.answer(q, 3, "hybrid")} for q,_ in questions]
    eval_queries = [{"query":q,"relevant_sources":[src]} for q,src in questions if src]
    metrics = {m:evaluate(corpus, eval_queries, 3, m) for m in ["bm25","hybrid"]}
data = json.dumps({"cases":cases,"metrics":metrics,"chunks":len(corpus.chunks)},ensure_ascii=True).replace("<","\\u003c")
html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EvidenceRAG · Evidence Explorer</title><style>
:root{--bg:#0f1725;--panel:#172335;--edge:#2b3e53;--text:#e6edf7;--muted:#9aadc1;--blue:#6eafff;--green:#6bd9b0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);font:15px system-ui;color:var(--text)}
main{max-width:1240px;margin:auto;padding:34px 30px}h1,h2,h3{letter-spacing:-.025em;margin:0}h1{font-size:36px}p{line-height:1.55;color:var(--muted)}small{color:var(--muted)}
header{display:flex;justify-content:space-between;align-items:center;margin-bottom:20px}.status{background:#193b3a;border:1px solid #25574d;color:var(--green);padding:9px 12px;border-radius:8px;font-weight:600}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}.metric,section{border:1px solid var(--edge);border-radius:13px;background:var(--panel);padding:22px}
.metric b{font-size:28px;display:block;margin-top:5px}.metric span{font-size:13px;color:var(--muted)} .layout{display:grid;grid-template-columns:1.3fr 1fr;gap:16px}
select{background:#0f1827;color:var(--text);border:1px solid var(--edge);font:inherit;width:100%;padding:13px;border-radius:8px;margin:16px 0}
.answer{background:#101d2b;border-left:3px solid var(--blue);padding:16px;border-radius:5px}.answer p{white-space:pre-wrap;color:#dce6ef}
.evidence{border:1px solid var(--edge);padding:15px;border-radius:9px;margin-top:12px}.evidence strong{color:var(--blue)}
.track{height:5px;background:#23374a;border-radius:8px;margin:10px 0}.track span{display:block;background:var(--green);height:100%;border-radius:8px}
table{width:100%;border-collapse:collapse}td,th{padding:11px;border-bottom:1px solid var(--edge);text-align:left}
@media(max-width:800px){.metrics{grid-template-columns:repeat(2,1fr)}.layout{grid-template-columns:1fr}main{padding:18px}}
</style><main><header><div><small>EvidenceRAG / v0.2</small><h1>Evidence Explorer</h1><p>Reproducible local retrieval · citation-level traceability</p></div><span class="status">● Offline demo</span></header>
<div class="metrics" id="metrics"></div><div class="layout"><section><h2>Question & grounded output</h2><select id="question" aria-label="Choose a demonstrated query"></select><div class="answer"><small id="mode"></small><div id="answer"></div></div><p>Extractive output quotes indexed passages. This is not a factual entailment check.</p></section><section><h2>Ranked source evidence</h2><p>Hybrid rank fusion • BM25 + sparse TF-IDF</p><div id="evidence"></div></section></div>
<section style="margin-top:16px"><h2>Retrieval evaluation</h2><p>Six labelled synthetic queries. These scores validate the demonstration corpus, not general performance.</p><table><thead><tr><th>Retrieval method</th><th>Recall@3</th><th>MRR@3</th></tr></thead><tbody id="evaluation"></tbody></table></section></main>
<script type="application/json" id="data">""" + data + """</script><script>
const d=JSON.parse(document.getElementById('data').textContent),el=(tag,txt,parent)=>{const v=document.createElement(tag);v.textContent=txt;if(parent)parent.append(v);return v};
const m=document.getElementById('metrics');for(const [k,v]of [['Indexed chunks',d.chunks],['Labelled queries',d.metrics.hybrid.queries.length],['Hybrid recall@3',d.metrics.hybrid.recall_at_k.toFixed(2)],['Hybrid MRR@3',d.metrics.hybrid.mrr_at_k.toFixed(2)]]){const c=el('div','',m);c.className='metric';el('span',k,c);el('b',v,c)}
const selector=document.getElementById('question');d.cases.forEach((c,i)=>{const o=el('option',c.question,selector);o.value=i});
for(const key of ['bm25','hybrid']){const r=el('tr','',document.getElementById('evaluation'));el('td',key.toUpperCase(),r);el('td',d.metrics[key].recall_at_k.toFixed(3),r);el('td',d.metrics[key].mrr_at_k.toFixed(3),r)}
function update(){const c=d.cases[Number(selector.value)].result,a=document.getElementById('answer'),ev=document.getElementById('evidence');a.replaceChildren();ev.replaceChildren();document.getElementById('mode').textContent=c.citation_status.toUpperCase().replaceAll('_',' ');for(const v of c.answer.split(String.fromCharCode(10,10)))el('p',v,a);const max=Math.max(...c.evidence.map(x=>x.score),0.0001);for(const [i,hit]of c.evidence.entries()){const b=el('div','',ev);b.className='evidence';el('strong','['+hit.id+'] '+hit.source,b);el('p','Rank '+(i+1)+' · chunk '+hit.chunk+' · RRF '+hit.score.toFixed(5),b);const t=el('div','',b);t.className='track';el('span','',t).style.width=(100*hit.score/max)+'%';el('small',hit.text,b)}if(!c.evidence.length)el('p','No matching sources. The engine abstained.',ev)}
selector.addEventListener('change',update);update();
</script></html>"""
(ROOT/"docs/demo/index.html").write_text(html,encoding="utf-8")
