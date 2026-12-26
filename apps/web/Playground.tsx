import {useEffect,useState} from 'react'
import {api,download,modelName as short,isChat,transcript,type Turn} from './client'

type Kind='local'|'kaggle'|'imported'
export type Adapter={id:string,job:string,kind:Kind,ref:string|null,created:string,model:string,method:string,
  objective:string,steps:number,rank:number|null,lr:number|null,seed:number|null,reward:{template:string,tokens?:number}|null,
  parent:string|null,hardware:string|null,base_key:string,test_before:number|null,test_after:number|null,
  test_size:number,label:string,notes:string,exports:{count:number,last:string|null},files:number,base_run?:string|null}
type Item={text:string,reference:string,history?:Turn[]}
type Sample={text:string,tokens:number,seconds:number,exact?:boolean,reward?:number}
type Summary={scored:number,exact:number,reward:number|null,tokens:number,seconds:number}
type Result={device:string,tokens:number,decoding:{mode:string,temperature:number,top_p:number,seed:number},
  objective:string,reward:{template:string}|null,columns:{id:string,label:string}[],
  items:{text:string,reference:string|null,history?:Turn[],outputs:Record<string,Sample>}[],summary:Record<string,Summary>}
type Session={id:string,status:string,location:'local'|'kaggle',ref:string|null,error:string|null,created:string,
  request:{adapters:string[],items:{text:string,reference:string|null,history?:Turn[]}[],tokens:number},result:Result|null}
type Brief={id:string,status:string,location:string,ref:string|null,error:string|null,created:string,
  adapters:string[],prompts:number,first:string}

const pending=(s?:{status:string})=>!!s&&['submitted','queued','running'].includes(s.status)
const name=(a?:Adapter)=>a?(a.label||a.id.slice(0,8)):'Unknown adapter'
const where=(k:Kind)=>k==='kaggle'?'Kaggle':k==='imported'?'Imported ZIP':'This computer'
const pct=(x:number|null|undefined)=>x==null?'—':Math.round(x*100)+'%'
const views=['Compare','Adapters','Sessions'] as const

function compatible(a:Adapter,first?:Adapter){
  if(!first||first.id===a.id)return ''
  if(a.base_key!==first.base_key||a.model!==first.model)return 'Different base weights'
  if(a.method!==first.method||a.objective!==first.objective)return 'Different method or objective'
  if(JSON.stringify(a.reward)!==JSON.stringify(first.reward))return 'Different reward'
  if((a.kind==='kaggle')!==(first.kind==='kaggle'))return a.kind==='kaggle'?'Kaggle run':'Not on Kaggle'
  return ''
}

export function Playground(){
  const [view,show]=useState<typeof views[number]>('Compare')
  const [items,list]=useState<Adapter[]>([])
  const [ready,loaded]=useState(false)
  const [error,warn]=useState('')
  const [picked,pick]=useState<string[]>([])
  const [prompts,edit]=useState<Item[]>([{text:'',reference:''}])
  const [tokens,limit]=useState(24)
  const [mode,decode]=useState<'greedy'|'sample'>('greedy')
  const [temperature,heat]=useState(.7)
  const [topP,nucleus]=useState(.95)
  const [seed,reseed]=useState(0)
  const [consent,allow]=useState(false)
  const [busy,lock]=useState('')
  const [session,open]=useState<Session>()
  const [history,record]=useState<Brief[]>([])
  const byId=Object.fromEntries(items.map(a=>[a.id,a]))
  const chosen=picked.map(id=>byId[id]).filter(Boolean)
  const first=chosen[0]
  const remote=first?.kind==='kaggle'
  const noBase=first?.kind==='imported'&&!chosen.some(a=>a.kind==='local')&&!first.base_run
  const filled=prompts.filter(p=>p.text.trim())
  const mismatch=!!first&&!isChat(first.model)&&filled.some(p=>p.history?.length)
  const waiting=!!busy||pending(session)

  function refresh(){
    return api<Adapter[]>('playground').then(rows=>{list(rows);return rows})
  }
  function refreshSessions(){api<Brief[]>('sessions').then(record).catch(e=>warn(String(e)))}
  useEffect(()=>{
    refresh().then(rows=>{
      const saved=sessionStorage.getItem('playground')
      if(saved)api<Session>('sessions/'+saved).then(open).catch(()=>sessionStorage.removeItem('playground'))
      else if(rows[0])pick([rows[0].id])
    }).catch(e=>warn(String(e))).finally(()=>loaded(true))
    refreshSessions()
  },[])
  useEffect(()=>{
    if(!pending(session)||!session)return
    let live=true
    const timer=setTimeout(()=>{
      api<Session>('sessions/'+session.id).then(next=>{if(live){open(next);warn('');if(!pending(next))refreshSessions()}})
        .catch(e=>{if(live){warn(String(e));open({...session,status:'disconnected'})}})
    },session.location==='kaggle'?20000:1500)
    return ()=>{live=false;clearTimeout(timer)}
  },[session])

  function toggle(id:string){
    allow(false)
    pick(p=>p.includes(id)?p.filter(x=>x!==id):p.length<3?[...p,id]:p)
  }
  async function loadHeldOut(){
    if(!first)return
    lock('prompts');warn('')
    try{
      const held=await api<{items:Item[],total:number}>(`playground/${first.id}/prompts`)
      // Reasoning is cut off before its answer at the usual limit, so use the one from training.
      if(first.reward?.template==='answer-v1'&&first.reward.tokens)limit(first.reward.tokens)
      edit(held.items.map(i=>({text:i.text,reference:i.reference??'',history:i.history})))
    }catch(e){warn(String(e))}finally{lock('')}
  }
  async function run(){
    lock('run');warn('');allow(false)
    try{
      const s=await api<Session>('sessions',{adapters:picked,tokens,consent,
        items:filled.map(p=>({text:p.text,reference:p.reference.trim()||null,history:p.history??[]})),
        decoding:{mode,temperature,top_p:topP,seed}})
      sessionStorage.setItem('playground',s.id);open(s);refreshSessions()
    }catch(e){warn(String(e))}finally{lock('')}
  }
  function reopen(s:Session){
    open(s);sessionStorage.setItem('playground',s.id)
    pick(s.request.adapters.filter(id=>byId[id]))
    edit(s.request.items.map(i=>({text:i.text,reference:i.reference??'',history:i.history})));limit(s.request.tokens)
    show('Compare')
  }
  const invalid=!chosen.length||!filled.length||!Number.isInteger(tokens)||tokens<1||tokens>256||(remote&&!consent)||noBase||mismatch
    ||(mode==='sample'&&(!(temperature>.05&&temperature<=2)||!(topP>0&&topP<=1)||!Number.isInteger(seed)||seed<0))

  return <>
    <nav aria-label="Playground view" className="subnav">{views.map(v=><button key={v} aria-pressed={view===v} onClick={()=>{show(v);warn('');if(v==='Sessions')refreshSessions()}}>{v}</button>)}</nav>
    {error&&<p role="alert">{error}</p>}
    {view==='Compare'&&<article className="play">
      <section><small>ADAPTERS · UP TO 3 · SAME BASE</small><h2>Models</h2>
      {!items.length?<p>{ready?'Complete a local run, sync a direct Kaggle run in Results, or import an adapter ZIP. Reports imported without weights cannot run.':'Loading adapters…'}</p>:
      <div className="picker">{items.map(a=>{
        const reason=picked.includes(a.id)?'':compatible(a,first)||(picked.length>=3?'Three selected':'')
        return <label key={a.id} className={'check pick'+(reason?' muted':'')}>
          <input type="checkbox" disabled={waiting||!!reason} checked={picked.includes(a.id)} onChange={()=>toggle(a.id)}/>
          <span><b>{name(a)}</b> · {short(a.model)} · {a.objective.toUpperCase()} {a.method.toUpperCase()}<br/>
          <small>{where(a.kind)} · {a.steps} steps{a.rank?` · r${a.rank}`:''} · held-out {pct(a.test_before)} → {pct(a.test_after)}{reason?' · '+reason:''}</small></span>
        </label>})}</div>}
      {noBase&&<p role="alert">This imported adapter needs a local run trained from the same base weights.</p>}
      {mismatch&&<p role="alert">Prompts with earlier messages need an adapter for a chat model. Remove those messages or select one.</p>}
      <h3>Prompts <small>{filled.length}/20</small></h3>
      {prompts.map((p,i)=><div key={i} className="prompt">
        {!!p.history?.length&&<details><summary>{p.history.length} earlier message{p.history.length===1?'':'s'} sent with this prompt</summary>
          <pre>{p.history.map(t=>`${t.role}: ${t.content}`).join('\n')}</pre>
          <button className="secondary" disabled={waiting} onClick={()=>{const next=[...prompts];next[i]={...p,history:undefined};edit(next);allow(false)}}>Remove earlier messages</button></details>}
        <textarea aria-label={'Prompt '+(i+1)} disabled={waiting} placeholder="Prompt" value={p.text} maxLength={4096}
          onChange={e=>{const next=[...prompts];next[i]={...p,text:e.target.value};edit(next);allow(false)}}/>
        <div className="row"><input aria-label={'Reference '+(i+1)} disabled={waiting} placeholder="Reference answer (optional, scores exact match)" value={p.reference} maxLength={4096}
          onChange={e=>{const next=[...prompts];next[i]={...p,reference:e.target.value};edit(next)}}/>
        <button className="secondary icon" aria-label={'Remove prompt '+(i+1)} disabled={waiting||prompts.length===1} onClick={()=>edit(prompts.filter((_,j)=>j!==i))}>×</button></div>
      </div>)}
      <div className="row">
        <button className="secondary" disabled={waiting||prompts.length>=20} onClick={()=>edit([...prompts,{text:'',reference:''}])}>Add prompt</button>
        <button className="secondary" disabled={waiting||!first||first.kind==='imported'} onClick={loadHeldOut}
          title={first?.kind==='imported'?'Exported adapters do not include data splits':''}>{busy==='prompts'?'Loading…':'Load held-out test set'}</button>
      </div>
      {first?.kind==='kaggle'&&<p>Held-out prompts download from the run's Kaggle output. Loading them uploads nothing.</p>}
      <div className="grid">
        <label>Maximum new tokens<input type="number" min={1} max={256} disabled={waiting} value={tokens||''} onChange={e=>limit(e.target.valueAsNumber)}/></label>
        <label>Decoding<select aria-label="Decoding" disabled={waiting} value={mode} onChange={e=>decode(e.target.value==='sample'?'sample':'greedy')}>
          <option value="greedy">Greedy</option><option value="sample">Sampling</option></select></label>
        {mode==='sample'&&<>
          <label>Temperature<input type="number" step="0.05" min={0.05} max={2} disabled={waiting} value={temperature} onChange={e=>heat(e.target.valueAsNumber)}/></label>
          <label>Top-p<input type="number" step="0.05" min={0.05} max={1} disabled={waiting} value={topP} onChange={e=>nucleus(e.target.valueAsNumber)}/></label>
          <label>Seed<input type="number" min={0} disabled={waiting} value={seed} onChange={e=>reseed(e.target.valueAsNumber)}/></label>
        </>}
      </div>
      {mode==='sample'&&<p>Each prompt reseeds before every model, so columns draw from the same random stream.</p>}
      {remote?<label className="check"><input type="checkbox" disabled={waiting} checked={consent} onChange={e=>allow(e.target.checked)}/>
        Send these prompts to a new private Kaggle notebook with the selected run outputs attached. Runs on {first?.method==='qlora'?'GPU':'CPU'} and uses your Kaggle quota.</label>
        :first&&<p>Runs offline on this computer. CUDA if available, otherwise CPU. QLoRA requires CUDA.</p>}
      <button disabled={waiting||invalid} onClick={run}>{waiting?'Working…':remote?'Compare on Kaggle':'Compare locally'}</button>
      </section>
      <section><small>{session?session.location.toUpperCase()+' · '+session.status.toUpperCase():'RESULTS'}</small><h2>Response comparison</h2>
        {session?<SessionView session={session} adapters={byId} retry={()=>open({...session,status:'submitted'})}/>
          :<p>Every column uses the same tokenized prompts, context limit and decoding settings. Timings exclude model loading and queue time.</p>}
      </section>
    </article>}
    {view==='Adapters'&&<Library items={items} ready={ready} refresh={refresh} warn={warn}
      use={id=>{pick([id]);show('Compare')}}/>}
    {view==='Sessions'&&<section className="wide"><small>SAVED ON THIS STUDIO</small><h2>Playground sessions</h2>
      {!history.length?<p>No sessions yet.</p>:<table className="sessions"><thead><tr><th>Started (UTC)</th><th>Adapters</th><th>Prompts</th><th>Status</th><th></th></tr></thead>
      <tbody>{history.map(h=><tr key={h.id}>
        <td>{h.created}<br/><small>{h.first.slice(0,60)}</small></td>
        <td>{h.adapters.map(id=>name(byId[id])).join(', ')}</td><td>{h.prompts} prompt{h.prompts===1?"":"s"}</td>
        <td>{h.location==='kaggle'?'Kaggle':'Local'} · {h.status}</td>
        <td><button className="secondary" onClick={()=>api<Session>('sessions/'+h.id).then(reopen).catch(e=>warn(String(e)))}>Open</button>
        <button className="secondary" disabled={pending(h)&&h.location==='local'} onClick={async()=>{
          if(!confirm('Delete this saved session? Its outputs will be removed from the studio.'))return
          try{await api('sessions/'+h.id,undefined,'DELETE');if(session?.id===h.id){open(undefined);sessionStorage.removeItem('playground')};refreshSessions()}catch(e){warn(String(e))}
        }}>Delete</button></td></tr>)}</tbody></table>}
    </section>}
  </>
}

function SessionView({session,adapters,retry}:{session:Session,adapters:Record<string,Adapter>,retry:()=>void}){
  const r=session.result
  return <>
    {session.ref&&<p><a href={'https://www.kaggle.com/code/'+session.ref} target="_blank" rel="noreferrer">Kaggle notebook</a> · {session.status}</p>}
    {session.status==='disconnected'&&<button onClick={retry}>Retry status check</button>}
    {pending(session)&&<p role="status">{session.location==='kaggle'?'Waiting for Kaggle. Status refreshes about every 20 seconds.':'Generating on this computer…'}</p>}
    {session.error&&<p role="alert">{session.error}</p>}
    {r&&<>
      <small>{r.device.toUpperCase()} · {r.decoding.mode==='greedy'?'GREEDY':`T ${r.decoding.temperature} · TOP-P ${r.decoding.top_p} · SEED ${r.decoding.seed}`} · LIMIT {r.tokens}</small>
      <table className="summary"><thead><tr><th>Model</th><th>{r.reward?.template==='answer-v1'?'Final answer':'Exact match'}</th>{r.reward&&<th>Mean reward</th>}<th>Tokens</th><th>Seconds</th></tr></thead>
      <tbody>{r.columns.map(c=>{const s=r.summary[c.id];return <tr key={c.id}>
        <td>{c.id==='base'?'Base model':name(adapters[c.id])||c.label}</td>
        <td>{s.scored?`${s.exact}/${s.scored}`:'—'}</td>{r.reward&&<td>{s.reward==null?'—':s.reward.toFixed(2)}</td>}
        <td>{s.tokens.toFixed(1)}</td><td>{s.seconds.toFixed(3)}</td></tr>})}</tbody></table>
      <p>{r.reward?.template==='answer-v1'?'Final answer compares the last number with the reference':'Exact match compares stripped text with the reference'}, as in training evaluation. {r.reward?`Reward uses the run's ${r.reward.template} scorer.`:''} Prompts without a reference are not scored. Small prompt sets give noisy estimates.</p>
      {r.items.map((item,i)=><div key={i} className="item">
        <small>PROMPT {i+1}</small><pre>{transcript(item.text,item.history)}</pre>
        {item.reference!=null&&<p>Reference · <code>{item.reference}</code></p>}
        <div className="answers" style={{gridTemplateColumns:`repeat(${r.columns.length},minmax(0,1fr))`}}>{r.columns.map(c=>{const s=item.outputs[c.id];return <div key={c.id}>
          <h3>{c.id==='base'?'Base':name(adapters[c.id])||c.label} {s.exact!==undefined&&<span className={s.exact?'ok':'bad'}>{s.exact?'✓ match':'✗'}</span>}</h3>
          <pre>{s.text.trim()?s.text:'No visible text'}</pre>
          <small>{s.tokens} tokens · {s.seconds.toFixed(3)} s{s.reward!==undefined?` · reward ${s.reward.toFixed(2)}`:''}</small>
        </div>})}</div>
      </div>)}
      <button className="secondary" onClick={()=>download({session:session.id,created:session.created,location:session.location,result:r},'playground-session.json')}>Save session JSON</button>
    </>}
  </>
}

function Library({items,ready,refresh,warn,use}:{items:Adapter[],ready:boolean,refresh:()=>Promise<Adapter[]>,warn:(s:string)=>void,use:(id:string)=>void}){
  const [drafts,draft]=useState<Record<string,{label:string,notes:string}>>({})
  const [status,note]=useState<Record<string,string>>({})
  const [busy,lock]=useState('')
  const say=(id:string,text:string)=>note(s=>({...s,[id]:text}))
  async function act(id:string,work:()=>Promise<void>){
    lock(id);warn('')
    try{await work()}catch(e){warn(String(e))}finally{lock('')}
  }
  async function exportZip(a:Adapter){
    const res=await fetch('/api/adapters/'+a.id,{headers:{Authorization:'Bearer '+sessionStorage.token}})
    if(!res.ok)throw Error((await res.json()).detail)
    const link=document.createElement('a')
    link.href=URL.createObjectURL(await res.blob())
    link.download='adapter-'+(a.label||a.id.slice(0,8)).replace(/[^A-Za-z0-9._-]+/g,'-')+'.zip'
    link.click();URL.revokeObjectURL(link.href)
    say(a.id,'ZIP verified against recorded hashes and downloaded');await refresh()
  }
  async function mergeModel(a:Adapter,download=false):Promise<void>{
    say(a.id,'Merging and checking answers. This can take a few minutes…')
    try{
      const r=await api<{needs_download?:string,folder:string,bytes:number,precision:string,warnings:string[],checks:{prompts:number,same_as_adapter:number}}>(`adapters/${a.id}/merge`,{download})
      if(r.needs_download){
        say(a.id,'')
        if(confirm(r.needs_download+'. Download it from Hugging Face (up to 1.5 GB)? No data is sent.'))return mergeModel(a,true)
        return
      }
      say(a.id,`Saved ${(r.bytes/1e6).toFixed(0)} MB (${r.precision}) in ${r.folder}. ${r.checks.same_as_adapter} of ${r.checks.prompts} answers match base plus adapter. ${r.warnings.join(' ')}`)
    }catch(e){say(a.id,'');throw e}
  }
  async function importZip(file:File){
    lock('import');warn('')
    try{
      const res=await fetch('/api/adapters/import',{method:'POST',body:file,
        headers:{Authorization:'Bearer '+sessionStorage.token,'Content-Type':'application/zip'}})
      const data=await res.json()
      if(!res.ok)throw Error(data.detail)
      await refresh();say(data.id,data.detail)
    }catch(e){warn(String(e))}finally{lock('')}
  }
  return <article className="library">
    <section className="wide"><small>EXPORT · VERIFY · IMPORT</small><h2>Adapter library</h2>
    <p>Adapters from completed local runs, synced Kaggle runs and imported GradientTensor ZIPs. IDs never change. Labels and notes are yours to edit. A ZIP holds adapter weights, tokenizer files and a manifest with the base fingerprint. It needs the matching original base to run. A merged model is complete and needs nothing else, but is as large as the base.</p>
    <label>Import adapter ZIP<input type="file" accept=".zip,application/zip" disabled={!!busy} onChange={e=>{const f=e.target.files?.[0];e.target.value='';if(f)importZip(f)}}/></label>
    {busy==='import'&&<p role="status">Verifying archive…</p>}
    {!items.length&&<p>{ready?'No adapters yet.':'Loading…'}</p>}
    {items.map(a=>{
      const d=drafts[a.id]??{label:a.label,notes:a.notes}
      const changed=d.label!==a.label||d.notes!==a.notes
      return <div key={a.id} className="adapter">
        <div className="head"><div><h3>{name(a)}</h3><small>{a.id} · {where(a.kind)}</small></div>
          <span className="tag">{a.objective.toUpperCase()} · {a.method.toUpperCase()}</span></div>
        <div className="facts">
          <div><b>{short(a.model)}</b>base</div><div><b>{a.steps||'—'}</b>steps</div>
          <div><b>{a.rank??'—'}</b>rank</div><div><b>{pct(a.test_before)} → {pct(a.test_after)}</b>held-out ({a.test_size||'—'})</div>
        </div>
        <p><small>BASE {a.base_key.slice(0,12)} · {a.files} FILES · {a.hardware||'—'}{a.parent?' · RESUMED FROM '+a.parent.slice(0,8):''} · CREATED {a.created} · EXPORTED {a.exports.count}×{a.exports.last?' · LAST '+a.exports.last:''}</small></p>
        {a.kind==='imported'&&<p>{a.base_run?`Runs locally using base from run ${a.base_run.slice(0,8)}.`:'No local run with this base. Train one from the same base model to use it in the playground.'}</p>}
        <div className="grid">
          <label>Label<input value={d.label} maxLength={80} placeholder="Display name" onChange={e=>draft({...drafts,[a.id]:{...d,label:e.target.value}})}/></label>
          <label>Notes<input value={d.notes} maxLength={1000} placeholder="What changed in this run" onChange={e=>draft({...drafts,[a.id]:{...d,notes:e.target.value}})}/></label>
        </div>
        {status[a.id]&&<p role="status" style={{overflowWrap:'anywhere'}}>{status[a.id]}</p>}
        <div className="row">
          <button disabled={!!busy} onClick={()=>use(a.id)}>Compare</button>
          <button className="secondary" disabled={!!busy||!changed} onClick={()=>act(a.id,async()=>{
            await api('adapters/'+a.id,d,'PUT');await refresh();say(a.id,'Saved')})}>Save label</button>
          <button className="secondary" disabled={!!busy} onClick={()=>act(a.id,()=>exportZip(a))}>{busy===a.id?'Working…':'Download ZIP'}</button>
          <button className="secondary" disabled={!!busy} onClick={()=>act(a.id,()=>mergeModel(a))}>Save merged model</button>
          <button className="secondary" disabled={!!busy} onClick={()=>act(a.id,async()=>{
            const r=await api<{ok:boolean,detail:string,files:number,base_checked:boolean}>(`adapters/${a.id}/verify`,{})
            say(a.id,(r.ok?'✓ ':'✗ ')+r.detail+(r.ok?` · ${r.files} adapter files${r.base_checked?' and base weights':''}`:''))})}>Verify files</button>
          {a.kind==='imported'&&<button className="secondary" disabled={!!busy} onClick={()=>{
            if(confirm('Remove this imported adapter from the studio? Its files will be deleted. Your ZIP is not affected.'))
              act(a.id,async()=>{await api('adapters/'+a.id,undefined,'DELETE');await refresh()})}}>Remove</button>}
        </div>
        {a.kind==='kaggle'&&<p><small>Download and verify fetch files from the Kaggle run output.</small></p>}
      </div>})}
    </section>
  </article>
}
