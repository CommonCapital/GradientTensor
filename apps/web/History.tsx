import {MeasuredPlot} from './MeasuredPlot'
import {useEffect,useState} from 'react'
import {api,modelRef} from './client'
import {usual} from './Lora'
import {mib} from './Memory'
import type {Result} from './Results'

type Entry={id:string,model:string,method:string,objective:string,hardware:string,created:string}
export function History({result,select}:{result?:Result,select:(r:Result)=>void}){
  const [items,list]=useState<Entry[]>([])
  const [other,compare]=useState<Result>()
  const [error,warn]=useState('')
  const [first,pick]=useState('')
  const [second,against]=useState('')
  const key=result?.report.job
  useEffect(()=>{
    let active=true
    api<Entry[]>('history').then(entries=>{
      if(!active)return
      list(entries)
      if(key)pick(key)
      else if(entries.length)pick(entries[0].id)
    }).catch(e=>warn(String(e)))
    return ()=>{active=false}
  },[key])
  useEffect(()=>{
    if(!first||first===key)return
    let active=true
    api<Result>('history/'+first).then(x=>{if(active)select(x)}).catch(e=>warn(String(e)))
    return ()=>{active=false}
  },[first])
  useEffect(()=>{
    let active=true
    compare(undefined)
    if(second&&second!==key)api<Result>('history/'+second).then(x=>{if(active)compare(x)}).catch(e=>warn(String(e)))
    return ()=>{active=false}
  },[second,key])
  const options=(exclude='')=>items.filter(i=>i.id!==exclude).map(i=><option key={i.id} value={i.id}>{modelRef(i.model).split('@')[0]} · {i.method} · {i.objective} · {i.id.slice(0,7)} · {i.created} UTC</option>)
  const a=result?.report,b=other?.report
  // Supervised reports from before the limit was recorded always used 12 tokens.
  const scoring=(r:Result['report'])=>r.data?.budget??(r.objective==='grpo'?undefined:12)
  // Reports from before these settings existed used twice the rank, no dropout and one example per update.
  const lora=(r:Result['report'])=>{const s=r.settings;return s?.rank?`${s.rank} / ${s.alpha??2*s.rank} / ${s.dropout??0}`:'—'}
  const layers=(r:Result['report'])=>!r.settings?'—':(r.settings.targets??usual(r.model)).join(', ')
  return <section><h2>Experiment history</h2>
    <p>{items.length} saved runs · saved in local SQLite, including generated text.</p>
    {error&&<p role="alert">{error}</p>}
    {!!items.length&&<label>Active report<select aria-label="Active report" value={first} onChange={e=>{pick(e.target.value);if(e.target.value===second)against('')}}>{options()}</select></label>}
    <MeasuredPlot entries={items} active={key} openRun={id=>{pick(id);if(id===second)against('')}}/>
    {items.length>1&&<label>Compare with<select aria-label="Compare with" value={second===key?'':second} onChange={e=>against(e.target.value)}><option value="">Choose another run</option>{options(key)}</select></label>}
    {a&&b&&a.job!==b.job&&<>
      <h3>Run comparison</h3>
      {(!a.split_hash||!b.split_hash||a.split_hash!==b.split_hash)&&<p role="status">{a.split_hash&&b.split_hash?'Different data splits.':'Matching splits cannot be verified.'} Compare scores with caution.</p>}
      {scoring(a)!==undefined&&scoring(b)!==undefined&&scoring(a)!==scoring(b)&&<p role="status">Different answer limits when scoring. Test match may differ for that reason alone.</p>}
      <table><thead><tr><th>Metric</th><th>{a.job.slice(0,7)}</th><th>{b.job.slice(0,7)}</th></tr></thead>
      <tbody>{[
        ['Model',modelRef(a.model),modelRef(b.model)],['Update',a.method,b.method],['Objective',a.objective,b.objective],
        ['Steps',a.steps,b.steps],['Hardware',a.hardware,b.hardware],
        ['Seconds',a.seconds.toFixed(1),b.seconds.toFixed(1)],
        ['Peak GPU',a.peak_bytes?mib(a.peak_bytes):'—',b.peak_bytes?mib(b.peak_bytes):'—'],
        ['Validation loss',a.after.loss.toFixed(4),b.after.loss.toFixed(4)],
        ['Test match',...([a,b].map(r=>(r.test_after.accuracy*100).toFixed(1)+'%'))],
        ['Rank / alpha / dropout',lora(a),lora(b)],['Adapted layers',layers(a),layers(b)],
        ['Learning rate',...[a,b].map(r=>r.settings?.lr??'—')],['Examples or groups per update',...[a,b].map(r=>r.settings?r.settings.accumulation??1:'—')],
        ['Precision',...[a,b].map(r=>r.settings?r.settings.precision??'standard':'—')],['Short examples batched',...[a,b].map(r=>r.settings?r.settings.batching?'Yes':'No':'—')],
        ['Answer limit',...[a,b].map(r=>scoring(r)===undefined?'—':scoring(r)+' tokens')],
        ['Reload',a.reload_verified?'Passed':'Unverified',b.reload_verified?'Passed':'Unverified']
      ].map(row=><tr key={row[0]}>{row.map((x,i)=><td key={i}>{x}</td>)}</tr>)}</tbody></table>
    </>}
  </section>
}
