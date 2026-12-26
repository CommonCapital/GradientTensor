import {Line} from './Line'
import {History} from './History'
import {api,modelRef,save} from './client'
import {mib} from './Memory'
import {useState} from 'react'
import {Outcome} from './Outcome'

type Range={correct:number,n:number,low:number,high:number}
export type Verdict={result:'improved'|'worse'|'unclear',p:number|null}
type Summary={verdict:Verdict,warnings:string[],progress:{step:number,loss:number,accuracy:number}[],test:{before:Range,after:Range,improved:number[]|null,regressed:number[]|null,examples:{prompt:string,reference:string,before:string,after:string}[]}}
const range=(x:Range)=>`${x.correct}/${x.n} · ${Math.round(100*x.low)}–${Math.round(100*x.high)}%`
type Score={cut?:number|null,loss:number,accuracy:number,predictions:string[]}
const stages:Record<string,string>={setup:'Loading',scoring:'Scoring',writing:'Writing answers',rewards:'Rewards',learning:'Learning',saving:'Saving',checking:'Final check'}
export type Result={report:{source?:{revision?:string}|null,parent_job?:string,resumed_from?:number,mps_sampled_bytes?:number,job:string,seconds:number,stage_seconds?:Record<string,number>,split_hash?:string,data?:{budget:number}|null,settings?:{rank?:number,lr?:number,alpha?:number,dropout?:number,targets?:string[],accumulation?:number,precision?:string,batching?:boolean},method?:string,memory?:{planned_bytes:number},peak_bytes?:number,train_peak_bytes?:number,reserved_bytes?:number,objective?:string,reward?:{template:string}|null,reward_scores?:{test:{before:{correctness:number,format:number},after:{correctness:number,format:number}}},model:string,steps:number,hardware:string,before:Score,after:Score,test_before:Score,test_after:Score,reload_verified:boolean},events:{loss?:number,reward?:number,flat?:boolean}[],summary?:Summary}
export function Results(){
  const [result,set]=useState<Result>()
  const [error,warn]=useState('')
  const r=result?.report
  const values=result?.events.flatMap(e=>typeof e.loss==='number'?[e.loss]:[])??[]
  const rollouts=result?.events.filter(e=>typeof e.reward==='number'&&typeof e.flat==='boolean')??[]
  const rl=r?.objective==='grpo'
  const peak=Math.max(...values,0.01)
  const s=result?.summary
  const top=Math.max(...(s?.progress.map(p=>p.loss)??[]),0.01)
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
      <small>{modelRef(r.model)} · {r.steps} STEPS · {r.hardware}</small>
      {s&&<Outcome key={r.job+'-outcome'} {...s.test} verdict={s.verdict}/>}
      {typeof r.parent_job==='string'&&typeof r.resumed_from==='number'&&<p>Continued from {r.parent_job.slice(0,7)} at step {r.resumed_from}. The chart and runtime cover this continuation.</p>}
      {typeof r.method==='string'&&<p>{r.method.toUpperCase()} · {rl?'GRPO':'SFT'}</p>}
      {typeof r.mps_sampled_bytes==='number'&&<p>Highest sampled Metal tensor allocation · {mib(r.mps_sampled_bytes)}</p>}
      {typeof r.peak_bytes==='number'&&<><h3>GPU memory</h3>
      <p>Peak allocated · {mib(r.peak_bytes)}<br/>
      {typeof r.train_peak_bytes==='number'&&<>Through training · {mib(r.train_peak_bytes)}<br/></>}
      {typeof r.reserved_bytes==='number'&&<>Peak reserved · {mib(r.reserved_bytes)}<br/></>}
      {typeof r.memory?.planned_bytes==='number'&&<>Planned · {mib(r.memory.planned_bytes)}</>}</p></>}
      {r.stage_seconds&&<><h3>Time · {Math.round(r.seconds)} s</h3>
      <p>{Object.entries(r.stage_seconds).filter(([,v])=>v>=.5).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`${stages[k]??k} ${Math.round(v)} s`).join(' · ')}</p></>}
      <h3>{rl?'Group reward':'Training loss'}</h3>
      {rl&&<p>{rollouts.length} {(r.settings?.accumulation??1)>1?'updates':'groups'} · {rollouts.filter(e=>e.flat).length} with identical scores{(r.settings?.accumulation??1)>1?' in every group':''}. Check test accuracy separately.</p>}
      <Line key={r.job} height={140} label={rl?'Reward by update':'Loss by training step'} points={(rl?rollouts.map(e=>e.reward!):values).map((v,i,series)=>[i*398/Math.max(1,series.length-1),136-v/(rl?1:peak)*132])}/>
      <table><thead><tr><th>Metric</th><th>Baseline</th><th>Trained</th></tr></thead>
      <tbody><tr><td>Validation loss</td><td>{r.before.loss.toFixed(3)}</td><td>{r.after.loss.toFixed(3)}</td></tr>
      <tr><td>{r.reward?.template==='answer-v1'?'Test final answer':'Test exact match'}</td>{[r.test_before,r.test_after].map((s,i)=><td key={i}>{(100*s.accuracy).toFixed(1)}%</td>)}</tr>
      {r.reward_scores&&(['correctness','format'] as const).map(k=><tr key={k}><td>{k==='format'?'Test well formed':'Test correct by reward'}</td><td>{(100*r.reward_scores!.test.before[k]).toFixed(1)}%</td><td>{(100*r.reward_scores!.test.after[k]).toFixed(1)}%</td></tr>)}
      {(r.data?.budget??0)>=16&&typeof r.test_before.cut==='number'&&typeof r.test_after.cut==='number'&&<tr><td>Test answers cut off</td>{[r.test_before,r.test_after].map((s,i)=><td key={i}>{s.cut}/{s.predictions.length}</td>)}</tr>}
      {s&&<tr><td>95% range</td><td>{range(s.test.before)}</td><td>{range(s.test.after)}</td></tr>}</tbody></table>
      {s?.test.improved&&s.test.regressed&&<p>{s.test.improved.length} test answers improved · {s.test.regressed.length} got worse</p>}
      {!!s?.warnings.length&&<div role="note"><h3>Read this first</h3><ul>{s.warnings.map(w=><li key={w}>{w}</li>)}</ul></div>}
      {!!s?.test.examples.length&&<details><summary>Answers that got worse</summary>{s.test.examples.map((x,i)=><pre key={i}>{x.prompt}{'\n'}expected {x.reference}{'\n'}{x.before||'∅'} → {x.after||'∅'}</pre>)}</details>}
      {s&&s.progress.length>1&&<><h3>Validation during training</h3>
      <Line key={r.job+'-validation'} height={100} label="Validation loss by step" points={s.progress.map(p=>[(p.step-s.progress[0].step)*398/Math.max(1,s.progress.at(-1)!.step-s.progress[0].step),96-p.loss/top*92])}/>
      <p>{s.progress.map(p=>`step ${p.step}: ${p.loss.toFixed(3)}, ${Math.round(100*p.accuracy)}%`).join(' · ')}</p></>}
      <p>Export reload {r.reload_verified?'verified':'unverified'}</p>
      <button className="secondary" onClick={async()=>{
        try{const c=await api<{name:string,text:string}>('history/'+r.job+'/card');save(c.text,c.name,'text/markdown');warn('')}catch(e){warn(String(e))}
      }}>Download model card ↓</button>
      <details><summary>Test generations · baseline → trained</summary>
      {r.test_after.predictions.map((p,i)=><pre key={i}>{r.test_before.predictions[i]?.trim()||'∅'} → {p.trim()||'∅'}</pre>)}</details>
    </>}
  </section></div>
}
