"""Interactive, self-contained QuantumMind dashboard."""
import html
import json


CSS = """
:root{--bg:#f7f7f5;--card:#fff;--fg:#1f2328;--mut:#6b7280;--line:#e5e7eb;--a:#2563eb;--hi:#dc2626;--lo:#16a34a}
@media(prefers-color-scheme:dark){:root{--bg:#14161a;--card:#1d2026;--fg:#e8eaed;--mut:#9aa3af;--line:#2e333b;--a:#60a5fa}}
*{box-sizing:border-box}body{margin:0;padding:24px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
h1{font-size:22px;margin:0 0 12px}h2{font-size:15px;margin:0 0 10px}.controls{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:16px}
label{color:var(--mut);font-size:12px}select{display:block;margin-top:3px;padding:7px 9px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:14px}.card{grid-column:span 12;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;overflow:auto}
@media(min-width:900px){.latest{grid-column:span 3}.timeline{grid-column:span 9}.chart{grid-column:span 6}.profile{grid-column:span 6}.wide{grid-column:span 12}}
.big{font-size:28px;font-weight:700}.mut{color:var(--mut)}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
.bar{display:grid;grid-template-columns:110px 1fr 60px;align-items:center;gap:8px;margin:5px 0}.track{height:10px;background:var(--line);border-radius:6px}.fill{height:10px;border-radius:6px;background:var(--a)}
.note{font-size:12px;color:var(--mut);margin-top:14px}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:0 0 14px}
.kpi{background:linear-gradient(135deg,var(--card),color-mix(in srgb,var(--card) 92%,var(--a)));border:1px solid var(--line);border-radius:12px;padding:13px 14px}
.kpi-label{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.08em}.kpi-value{font-size:20px;font-weight:760;margin-top:3px}.kpi-detail{color:var(--mut);font-size:12px}
.badge{display:inline-block;padding:2px 7px;border-radius:999px;font-size:10px;margin-right:7px}.classical{background:#dbeafe;color:#1d4ed8}.quantum{background:#ede9fe;color:#6d28d9}
.legend{display:flex;gap:16px;color:var(--mut);font-size:12px;margin:-3px 0 8px}.legend i{display:inline-block;width:18px;height:3px;margin-right:5px;vertical-align:middle}.legend b{display:inline-block;width:12px;height:12px;margin-right:5px;vertical-align:middle;opacity:.12;background:var(--hi)}
@media(max-width:800px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}}
.timeline-svg{width:100%;height:auto}svg text{fill:var(--mut);font-size:11px}
"""


def render_dashboard(path, subject, model_name, p, y, profile, group_imp, top_feats,
                     comparison, personalization, data_note, dashboard_data=None):
    payload = dashboard_data or {}
    payload_json = json.dumps(payload)
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>QuantumMind dashboard</title>
<style>{CSS}</style></head><body>
<h1>QuantumMind - cognitive state dashboard</h1>
<div class="controls">
<label>Held-out subject<select id="subject"></select></label>
<label>Model<select id="model"></select></label>
<label>Probability<select id="probability"><option value="calibrated">Calibrated</option><option value="raw">Uncalibrated</option></select></label>
<label>Personalization<select id="personalization"><option value="0.00">0%</option><option value="0.05">5%</option><option value="0.10">10%</option></select></label>
</div>
<div class="kpis">
<div class="kpi"><div class="kpi-label">Best Classical</div><div class="kpi-value" id="kpi-classical"></div><div class="kpi-detail" id="kpi-classical-detail"></div></div>
<div class="kpi"><div class="kpi-label">Best Quantum</div><div class="kpi-value" id="kpi-quantum"></div><div class="kpi-detail" id="kpi-quantum-detail"></div></div>
<div class="kpi"><div class="kpi-label">Calibration Gain</div><div class="kpi-value" id="kpi-calibration"></div><div class="kpi-detail" id="kpi-calibration-detail"></div></div>
<div class="kpi"><div class="kpi-label">Personalization Boost</div><div class="kpi-value" id="kpi-personal"></div><div class="kpi-detail" id="kpi-personal-detail"></div></div>
</div>
<div class="grid">
<div class="card latest"><h2>Latest window</h2><div id="latest" class="big"></div><div id="confidence" class="mut"></div><div id="drift" class="mut" style="margin-top:8px"></div></div>
<div class="card timeline"><h2>Predicted workload over time</h2><div class="legend"><span><i style="background:var(--a)"></i>Predicted P(high)</span><span><b></b>True high-workload blocks</span></div><div id="timeline"></div></div>
<div class="card chart"><h2>Top features</h2><div id="features"></div></div>
<div class="card chart"><h2>By signal group</h2><div id="groups"></div></div>
<div class="card profile"><h2>Individual cognitive profile</h2><table id="profile"></table><div id="theta" class="mut" style="margin-top:8px"></div></div>
<div class="card wide"><h2>Classical vs quantum (LOSO)</h2><table id="comparison"></table></div>
<div class="card wide"><h2>Effect of personalization</h2><div class="mut" style="font-size:12px;margin:-5px 0 8px">Evaluates the selected held-out subject; 0% differs from the full LOSO average table above.</div><table id="personalizationTable"></table></div>
</div><p class="note">{html.escape(data_note)}</p>
<script>
const data={payload_json};
function esc(v){{return String(v).replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',\"'\":\"&#39;\"}})[c]);}}
function init(){{
  for(const s of data.subjects) document.getElementById('subject').add(new Option(s,s));
  for(const m of data.models) document.getElementById('model').add(new Option(m,m));
  document.getElementById('subject').value=data.subjects.at(-1);
  document.getElementById('model').value=data.models.includes('QSVM (ZZ map)')?'QSVM (ZZ map)':data.models[0];
  ['subject','model','probability','personalization'].forEach(id=>document.getElementById(id).addEventListener('change',render));
  renderComparison();renderPersonalization();render();
}}
function state(){{
  const s=document.getElementById('subject').value,m=document.getElementById('model').value,p=document.getElementById('probability').value,f=document.getElementById('personalization').value;
  return data.demo[s][m+'|'+f] || data.demo[s][data.models[0]+'|'+f];
}}
function bars(el,items,color='#2563eb'){{
  const mx=Math.max(...items.map(v=>Math.abs(v[1])),1e-9);
  el.innerHTML=items.map(([k,v])=>`<div class="bar"><span>${{esc(k)}}</span><div class="track"><div class="fill" style="width:${{Math.abs(v)/mx*100}}%;background:${{color}}"></div></div><span>${{v>=0?'+':''}}${{v.toFixed(3)}}</span></div>`).join('');
}}
function render(){{
  const d=state(),prob=document.getElementById('probability').value,p=d[prob],last=p[p.length-1]||0;
  document.getElementById('latest').textContent=(last>=.5?'HIGH':'LOW')+' workload';
  document.getElementById('latest').style.color=(last>=.5?'var(--hi)':'var(--lo)');
  document.getElementById('confidence').textContent=`confidence ${{(Math.max(last,1-last)*100).toFixed(0)}}% - P(high)=${{last.toFixed(2)}}`;
  const drift=(p.slice(-10).reduce((a,b)=>a+b,0)/Math.max(p.slice(-10).length,1))-(p.slice(0,10).reduce((a,b)=>a+b,0)/Math.max(p.slice(0,10).length,1));
  document.getElementById('drift').textContent=`Session drift: ${{drift>=0?'+' :' '}}${{drift.toFixed(2)}} in P(high)`;
  timeline(p,d.y);
  bars(document.getElementById('features'),d.top_features,'#2563eb');
  bars(document.getElementById('groups'),Object.entries(d.group_importance).sort((a,b)=>b[1]-a[1]),'#16a34a');
  profile(d.profile);
  renderKPIs();
  renderPersonalization();
}}
function timeline(p,y){{
  const w=700,h=190,left=32,right=10,top=12,bottom=24,n=p.length;
  const sx=i=>left+i*(w-left-right)/Math.max(n-1,1),sy=v=>top+(1-v)*(h-top-bottom);
  let grid='',shade='',line='',sm=[];
  for(const v of [0,.5,1])grid+=`<line x1="${{left}}" x2="${{w-right}}" y1="${{sy(v)}}" y2="${{sy(v)}}" stroke="var(--line)"/><text x="2" y="${{sy(v)+4}}">${{v.toFixed(1)}}</text>`;
  for(let i=0;i<n;i++){{if(y[i]===1)shade+=`<rect x="${{sx(i)-3}}" y="${{top}}" width="6" height="${{h-top-bottom}}" fill="var(--hi)" opacity=".08"/>`;line+=`${{sx(i).toFixed(1)}},${{sy(p[i]).toFixed(1)}} `;}}
  for(let i=0;i<n;i++){{let a=Math.max(0,i-2),b=Math.min(n,i+3),v=p.slice(a,b).reduce((x,z)=>x+z,0)/(b-a);sm.push(v);}}
  const smooth=sm.map((v,i)=>`${{sx(i).toFixed(1)}},${{sy(v).toFixed(1)}}`).join(' ');
  document.getElementById('timeline').innerHTML=`<svg class="timeline-svg" viewBox="0 0 ${{w}} ${{h}}">${{grid}}${{shade}}<polyline points="${{line}}" fill="none" stroke="var(--a)" opacity=".45"/><polyline points="${{smooth}}" fill="none" stroke="var(--a)" stroke-width="2.5"/><text x="${{left}}" y="${{h-5}}">window index (time)</text></svg>`;
}}
function profile(v){{
  const keys=Object.keys(v.baseline_z),rows=['<tr><th>Group</th><th>Baseline z</th><th>Reactivity |d|</th></tr>'];
  for(const k of keys)rows.push(`<tr><td>${{esc(k)}}</td><td>${{v.baseline_z[k].toFixed(2)}}</td><td>${{v.reactivity_d[k].toFixed(2)}}</td></tr>`);
  document.getElementById('profile').innerHTML=rows.join('');
  document.getElementById('theta').textContent=`Theta trend: ${{v.theta_trend_per_session>=0?'+' :' '}}${{v.theta_trend_per_session.toFixed(3)}} log-power`;
}}
function renderKPIs(){{
  const classical=['SVM-RBF','SVM-RBF (PCA-matched)','Random Forest','MLP (deep baseline)','XGBoost'];
  const quantum=['VQC','VQC (no entanglement)','QNN (re-uploading)','QSVM (ZZ map)','QSVM (product map)'];
  const pick=(names,winner)=>{{
    const rows=data.comparison.filter(r=>names.includes(r.Model));
    return rows.reduce((a,r)=>Number(r['Balanced acc'])>Number(a['Balanced acc'])?r:a,rows[0]||{{}});
  }};
  const bestC=pick(classical),bestQ=pick(quantum);
  document.getElementById('kpi-classical').textContent=bestC.Model||'—';
  document.getElementById('kpi-classical-detail').textContent=`Balanced acc ${{Number(bestC['Balanced acc']).toFixed(3)}} · AUC ${{Number(bestC.AUC).toFixed(3)}}`;
  document.getElementById('kpi-quantum').textContent=bestQ.Model||'—';
  document.getElementById('kpi-quantum-detail').textContent=`Balanced acc ${{Number(bestQ['Balanced acc']).toFixed(3)}} · AUC ${{Number(bestQ.AUC).toFixed(3)}}`;
  const cal=data.comparison.map(r=>({{name:r.Model,raw:Number(r['ECE raw']),cal:Number(r['ECE calibrated']),gain:Number(r['ECE raw'])-Number(r['ECE calibrated'])}}))
    .reduce((a,r)=>r.gain>a.gain?r:a,{{name:'—',raw:0,cal:0,gain:0}});
  document.getElementById('kpi-calibration').textContent=`-${{cal.gain.toFixed(3)}} ECE`;
  document.getElementById('kpi-calibration-detail').textContent=`${{cal.name}} · ${{cal.raw.toFixed(3)}} → ${{cal.cal.toFixed(3)}}`;
  const s=document.getElementById('subject').value,m=document.getElementById('model').value;
  function balanced(key){{
    const d=data.demo[s][key]; if(!d)return NaN;
    const prob=document.getElementById('probability').value,p=d[prob];
    let sens=0,spec=0,yp=[0,0],yn=[0,0];
    for(let i=0;i<p.length;i++){{
      const pred=p[i]>=.5?1:0;if(d.y[i]){{yp[1]++;yp[0]+=pred}}else{{yn[1]++;yn[0]+=1-pred}}
    }}
    sens=yp[1]?yp[0]/yp[1]:0;spec=yn[1]?yn[0]/yn[1]:0;return (sens+spec)/2;
  }}
  const per=data.personalization_by_subject[s]&&data.personalization_by_subject[s][m];
  const zero=per?per['0']:NaN,ten=per?per['10']:NaN,jump=isNaN(zero)||isNaN(ten)?0:ten-zero;
  document.getElementById('kpi-personal').textContent=`${{jump>=0?'+' :' '}}${{jump.toFixed(3)}}`;
  document.getElementById('kpi-personal-detail').textContent=`${{m}} · subject ${{s}} · ${{isNaN(zero)?'—':zero.toFixed(3)}} → ${{isNaN(ten)?'—':ten.toFixed(3)}}`;
}}
function renderComparison(){{
  const cols=['Model','Balanced acc','F1 (macro)','AUC','ECE raw','ECE calibrated','AUC calibrated','Acc (noisy)','Fit s'];
  const highlightCols=['Balanced acc','F1 (macro)','AUC','AUC calibrated','Acc (noisy)','ECE raw','ECE calibrated'];
  const best={{}};
  for(const c of highlightCols){{
    const vals=data.comparison.map(r=>Number(r[c])).filter(v=>!isNaN(v));
    best[c]=c.startsWith('ECE')?Math.min(...vals):Math.max(...vals);
  }}
  const head='<tr>'+cols.map(c=>'<th>'+esc(c)+'</th>').join('')+'</tr>';
  const body=data.comparison.map(r=>{{
    const quantum=['VQC','VQC (no entanglement)','QNN (re-uploading)','QSVM (ZZ map)','QSVM (product map)'].includes(r.Model);
    const cells=cols.map(c=>{{
      if(c==='Model')return `<td><span class="badge ${{quantum?'quantum':'classical'}}">${{quantum?'Quantum':'Classical'}}</span>${{esc(r[c])}}</td>`;
      const v=r[c]||'—',hit=highlightCols.includes(c)&&Number(v)===best[c];
      return `<td>${{hit?'&nbsp;<strong>'+esc(v)+'</strong>':esc(v)}}</td>`;
    }}).join('');
    return '<tr>'+cells+'</tr>';
  }}).join('');
  document.getElementById('comparison').innerHTML=head+body;
  const existing=document.getElementById('calibration-note');
  if(!existing)document.getElementById('comparison').insertAdjacentHTML('afterend','<p id="calibration-note" class="mut" style="font-size:12px;margin:8px 0 0">Post-hoc temperature-scaling calibration is monotonic, so calibrated AUC matches raw AUC while lowering ECE.</p>');
}}
function renderPersonalization(){{
  const s=document.getElementById('subject').value,m=document.getElementById('model').value;
  const rows=[],cols=['Model','0% (none)','5% calib','10% calib'];
  for(const name of data.models){{
    const vals=data.personalization_by_subject[s]&&data.personalization_by_subject[s][name];
    if(vals)rows.push({{Model:name,'0% (none)':vals['0'].toFixed(3),'5% calib':vals['5'].toFixed(3),'10% calib':vals['10'].toFixed(3)}});
  }}
  document.getElementById('personalizationTable').innerHTML='<tr>'+cols.map(c=>'<th>'+esc(c)+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+cols.map(c=>'<td>'+((c==='Model'&&r[c]===m)?'<strong>'+esc(r[c])+'</strong>':esc(r[c]))+'</td>').join('')+'</tr>').join('');
}}
init();
</script></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
