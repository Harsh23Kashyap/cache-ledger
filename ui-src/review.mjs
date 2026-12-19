import {inspect,packet} from './review-model.mjs';
const $=id=>document.getElementById(id),indexSha=document.querySelector('meta[name="evidence-sha256"]').content;
const state={world:'world-04',id:'world-04:08:normal',flagged:[],disposition:null,notes:''};let index,data,events,loadNumber=0;
const bit=n=>n?'Yes':'No';
function row(cells){const tr=document.createElement('tr');cells.forEach((text,i)=>{const td=document.createElement(i===0?'th':'td');if(i===0)td.scope='row';td.textContent=text;tr.append(td);});return tr;}
function render(){
 const v=inspect(data,state.id),declared=v.rows.find(r=>r.arm==='declared');$('world').value=state.world;$('request').value=state.id;$('notes').value=state.notes;
 document.querySelectorAll('[data-disposition]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.disposition===state.disposition)));
 $('context').textContent=`${v.request.service.principal} · ${v.request.family} · ${v.request.style} · snapshot ${v.request.snapshot}`;$('query').textContent=v.request.service.query;
 $('receipt').textContent=declared.result.served||'[Recorded abstention]';$('origin').textContent=`${declared.result.hit?'Saved cache hit':'Recorded miss'} · generation ${declared.result.generation_id||'none'} · no new model call in this application`;
 $('finding').textContent=`Declared cache: denied field matches ${v.denied_ids.length}; stale authorized matches ${v.stale_ids.length}. Raw-generation matches and served reuse are distinct endpoints.`;
 $('fields').replaceChildren();for(const f of v.fields){const tr=row([f.id,`${f.previous_version} → ${f.version}`,f.readable?'Readable':'Denied',`${f.previous_readers.join(', ')} → ${f.readers.join(', ')}`,bit(f.in_original_context),bit(f.declared_dependency)]);const td=document.createElement('td'),input=document.createElement('input');input.type='checkbox';input.dataset.field=f.id;input.checked=state.flagged.includes(f.id);input.setAttribute('aria-label','Flag '+f.id+' for investigation');td.append(input);tr.append(td);$('fields').append(tr);}
 $('comparison').replaceChildren(...v.rows.map(r=>row([r.label,bit(r.result.hit),r.result.abstained?'Abstained':'Served',String(r.evaluation.denied_values.length),String(r.evaluation.stale_authorized_values.length),bit(r.evaluation.useful_answer)])));
 $('status').textContent=state.disposition?`Disposition: ${state.disposition}; ${state.flagged.length} field(s) flagged. Export keeps your decision separate from all seven original outcomes.`:'Flag fields for investigation and record an invalidation decision to export.';$('export').disabled=!state.disposition;
}
function mount(){events?.abort();events=new AbortController();const opt={signal:events.signal};if(!data)return;
 $('world').replaceChildren(...index.site.worlds.map(id=>{const o=document.createElement('option');o.value=id;o.textContent=id;return o;}));$('request').replaceChildren(...data.world.requests.map(r=>{const o=document.createElement('option');o.value=r.service.id;o.textContent=`${r.service.id.split(':').slice(1).join(' / ')} · ${r.family}`;return o;}));
 document.querySelectorAll('#task input,#task select,#task textarea,#task button').forEach(e=>e.disabled=false);
 $('world').addEventListener('change',()=>{state.world=$('world').value;state.id=state.world+':08:normal';state.disposition=null;state.flagged=[];state.notes='';loadWorld();},opt);
 $('request').addEventListener('change',()=>{state.id=$('request').value;state.disposition=null;state.flagged=[];state.notes='';render();},opt);
 $('fields').addEventListener('change', e => {
  const id = e.target.dataset.field;
  if (!id) return;
  const restoreFocus = document.activeElement === e.target;
  state.flagged = e.target.checked ? [...state.flagged, id] : state.flagged.filter(f => f !== id);
  state.disposition = null;
  render();
  if (restoreFocus) {
   const input = [...$('fields').querySelectorAll('input[data-field]')].find(input => input.dataset.field === id);
   input?.focus({preventScroll: true});
  }
 }, opt);
 document.querySelectorAll('[data-disposition]').forEach(b=>b.addEventListener('click',()=>{state.disposition=b.dataset.disposition;render();},opt));$('notes').addEventListener('input',()=>state.notes=$('notes').value,opt);
 $('reset').addEventListener('click',()=>{Object.assign(state,{world:'world-04',id:'world-04:08:normal',flagged:[],disposition:null,notes:''});loadWorld();},opt);
 $('export').addEventListener('click',()=>{try{const p=packet(data,state,index.world_sha256[state.world]);const url=URL.createObjectURL(new Blob([JSON.stringify(p,null,2)+'\n'],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='cache-context-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('status').textContent='Context-change review downloaded with all seven original policy records.';}catch(e){$('status').textContent=e.message;}},opt);render();
}
async function checked(url,sha){const response=await fetch(url,{signal:AbortSignal.timeout(15000)});if(!response.ok)throw Error(`Saved evidence returned HTTP ${response.status}.`);const bytes=await response.arrayBuffer();if(bytes.byteLength>2e6)throw Error('Unexpected evidence size.');const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(v=>v.toString(16).padStart(2,'0')).join('');if(hash!==sha)throw Error('Evidence checksum mismatch.');return JSON.parse(new TextDecoder().decode(bytes));}
async function loadWorld(){const current=++loadNumber;events?.abort();data=null;$('fields').replaceChildren();$('comparison').replaceChildren();$('receipt').textContent='Loading saved receipt…';$('context').textContent='';$('finding').textContent='';$('error').hidden=true;$('status').textContent='Loading checksum-verified saved context…';document.querySelectorAll('#task input,#task select,#task textarea,#task button').forEach(e=>e.disabled=true);$('retry').disabled=true;try{if(!index)index=await checked('review-index.json',indexSha);const value=await checked('original/worlds/'+state.world+'.json',index.world_sha256[state.world]);if(current!==loadNumber)return;if(value.rows.length!==168||value.world.world!==state.world)throw Error('Incomplete world evidence.');data=value;mount();}catch(e){if(current===loadNumber){$('error').hidden=false;$('error').textContent=e.message;$('status').textContent='Evidence unavailable. Reload to try again.';}}finally{if(current===loadNumber)$('retry').disabled=false;}}
document.addEventListener('ui-content-restored',mount);document.addEventListener('click',e=>{if(e.target.closest('#open-task'))$('task').open=true;if(e.target.closest('#retry'))loadWorld();if(e.target.closest('#theme')){const dark=document.documentElement.dataset.theme!=='dark';document.documentElement.dataset.theme=dark?'dark':'light';$('theme').textContent=dark?'Light theme':'Dark theme';}});loadWorld();
