import {History} from './History'
import {api} from './client'
import {mib} from './Memory'
import {useState} from 'react'

type Score={loss:number,accuracy:number,predictions:string[]}
export type Result={report:{parent_job?:string,resumed_from?:number,mps_sampled_bytes?:number,job:string,seconds:number,split_hash?:string,method?:string,memory?:{planned_bytes:number},peak_bytes?:number,train_peak_bytes?:number,reserved_bytes?:number,objective?:string,model:string,steps:number,hardware:string,before:Score,after:Score,test_before:Score,test_after:Score,reload_verified:boolean},events:{loss?:number,reward?:number,flat?:boolean}[]}
export function Results(){
  const [result,set]=useState<Result>()
  const [error,warn]=useState('')
  const r=result?.report
  const values=result?.events.flatMap(e=>typeof e.loss==='number'?[e.loss]:[])??[]
  const rollouts=result?.events.filter(e=>typeof e.reward==='number'&&typeof e.flat==='boolean')??[]
  const rl=r?.objective==='grpo'
  const peak=Math.max(...values,0.01)
  return <div className="right"><History result={result} select={set}/><section><h2>Run report</h2>
    <label>Import results.json into local history
      <input type="file" accept=".json" onChange={async e=>{
        const file=e.target.files?.[0]
        if(!file)return
        try{
          if(file.size>5e6)throw Error()
          const data:Result=JSON.parse(await file.text())
          const h=data.report
          if(typeof h.model!=='string'||typeof h.hardware!=='string'||!Number.isInteger(h.steps)||
            ![h.before,h.after,h.test_before,h.test_after].every(s=>Number.isFinite(s.loss)&&Number.isFinite(s.accuracy)&&Array.isArray(s.predictions)&&s.predictions.every(p=>typeof p==='string'))||
            !Array.isArray(data.events)||data.events.length>3000||!data.events.every(x=>x&&typeof x==='object'))throw Error()
          const id=await api<string>('history',data)
          set(await api<Result>('history/'+id));warn('')
        }catch(err){warn('Could not import results.json. '+String(err))}
      }}/>
    </label>
    {error&&<p role="alert">{error}</p>}
    {!r?<p>Completed local and directly submitted Kaggle runs appear here. You can also import a notebook report manually.</p>:<>
      <small>{r.model} · {r.steps} STEPS · {r.hardware}</small>
      {typeof r.parent_job==='string'&&typeof r.resumed_from==='number'&&<p>Continued from {r.parent_job.slice(0,7)} at step {r.resumed_from}. The chart and runtime cover this continuation.</p>}
      {typeof r.method==='string'&&<p>{r.method.toUpperCase()} · {rl?'GRPO':'SFT'}</p>}
      {typeof r.mps_sampled_bytes==='number'&&<p>Highest sampled Metal tensor allocation · {mib(r.mps_sampled_bytes)}</p>}
      {typeof r.peak_bytes==='number'&&<><h3>GPU memory</h3>
      <p>Peak allocated · {mib(r.peak_bytes)}<br/>
      {typeof r.train_peak_bytes==='number'&&<>Through training · {mib(r.train_peak_bytes)}<br/></>}
      {typeof r.reserved_bytes==='number'&&<>Peak reserved · {mib(r.reserved_bytes)}<br/></>}
      {typeof r.memory?.planned_bytes==='number'&&<>Planned · {mib(r.memory.planned_bytes)}</>}</p></>}
      <h3>{rl?'Group reward':'Training loss'}</h3>
      {rl&&<p>{rollouts.length} groups · {rollouts.filter(e=>e.flat).length} with identical scores. Check test accuracy separately.</p>}
      <svg viewBox="0 0 400 140" aria-label={rl?"Reward by group":"Loss by training step"}><polyline fill="none" stroke="#344fcd" strokeWidth="2" points={(rl?rollouts.map(e=>e.reward!):values).map((v,i,series)=>[i*398/Math.max(1,series.length-1),136-v/(rl?1:peak)*132].join(',')).join(' ')}/></svg>
      <table><thead><tr><th>Metric</th><th>Baseline</th><th>Trained</th></tr></thead>
      <tbody><tr><td>Validation loss</td><td>{r.before.loss.toFixed(3)}</td><td>{r.after.loss.toFixed(3)}</td></tr>
      <tr><td>Test exact match</td>{[r.test_before,r.test_after].map((s,i)=><td key={i}>{(100*s.accuracy).toFixed(1)}%</td>)}</tr></tbody></table>
      <p>Export reload {r.reload_verified?'verified':'unverified'}</p>
      <details><summary>Test generations · baseline → trained</summary>
      {r.test_after.predictions.map((p,i)=><pre key={i}>{r.test_before.predictions[i]?.trim()||'∅'} → {p.trim()||'∅'}</pre>)}</details>
    </>}
  </section></div>
}
