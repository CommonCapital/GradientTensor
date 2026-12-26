import {CloudProgress,rememberLaunch,observeCloud} from './RunProgress'
import {CliCommand} from './CliCommand'
import {Resume} from './Resume'
import {useState,useEffect} from 'react'
import {api,type Spec} from './client'
import {Memory} from './Memory'

type Support={missing:string[],kaggle:boolean}
export function Execution({job,valid,portable,busy,started}:{job:Spec,valid:boolean,portable:boolean,busy:boolean,started:()=>void}){
  const [local,location]=useState(false)
  const [cloudCpu,cloudDevice]=useState(false)
  const [compute,device]=useState('auto')
  const [hardware,identify]=useState<{cuda:boolean,mps:boolean}>()
  const [probeError,problem]=useState('')
  useEffect(()=>{
    if(!local)return
    let live=true
    problem('');identify(undefined)
    api<{cuda:boolean,mps:boolean}>('devices').then(x=>{if(live)identify(x)})
      .catch(e=>{if(live)problem(String(e))})
    return ()=>{live=false}
  },[local])
  const metal=local&&compute==='mps'
  const cpu=local?(compute==='cpu'||(compute==='auto'&&hardware?.cuda===false)):cloudCpu
  const [offline,cache]=useState(true)
  const [owner,account]=useState('')
  const [consent,allow]=useState(false)
  const [running,lock]=useState(false)
  const [error,warn]=useState('')
  const [support,detect]=useState<Support>()
  useEffect(()=>{api<Support>('execution').then(detect).catch(e=>warn(String(e)))},[])
  useEffect(()=>{allow(false);warn('')},[local,owner,job.rows,job.model,job.method,job.objective,cpu])
  const missing=support?.missing.filter(p=>p==='trl'?job.objective==='grpo':p==='bitsandbytes'?job.method==='qlora':true)??[]
  const cuda=job.method==='qlora'
  const incompatible=metal&&(cuda||job.objective!=='sft')
  const unavailable=local&&compute!=='cpu'&&(!hardware||(compute==='cuda'&&!hardware.cuda)||(metal&&!hardware.mps))
  const blocked=!valid||running||busy||!support||(cpu&&cuda)||incompatible||unavailable
  async function start(){
    if(!(document.getElementById('config') as HTMLFormElement).reportValidity())return
    lock(true);warn('')
    try{
      const id=local?await api<string>('jobs?device='+compute+'&offline='+offline,job)
        :await api<string>('cloud',{owner,consent,accelerator:cpu?'cpu':'gpu',spec:job})
      rememberLaunch(id,job.steps)
      allow(false);started()
    }catch(e){warn(String(e))}finally{lock(false)}
  }
  return <>
    <h3>Run on</h3>
    <nav aria-label="Execution location">
      <button disabled={running} aria-pressed={local} onClick={()=>location(true)}>This computer</button>
      <button disabled={running} aria-pressed={!local} onClick={()=>location(false)}>Kaggle</button>
    </nav>
    <label>Compute<select aria-label="Compute" disabled={running} value={local?compute:cloudCpu?'cpu':'gpu'} onChange={e=>local?device(e.target.value):cloudDevice(e.target.value==='cpu')}>
      {local?<><option value="auto">Automatic · {hardware?.cuda?'CUDA':hardware?'CPU':'detecting'}</option>
      <option value="cuda" disabled={!hardware?.cuda}>NVIDIA CUDA{hardware&&!hardware.cuda?' · unavailable':''}</option>
      <option value="mps" disabled={!hardware?.mps||cuda||job.objective!=='sft'}>Apple Metal · experimental{hardware&&!hardware.mps?' · unavailable':''}</option></>:<option value="gpu">Kaggle GPU · T4</option>}
      <option value="cpu">CPU only</option>
    </select></label>
    {local&&probeError&&<p role="alert">{probeError}</p>}
    {cpu&&cuda&&<p role="alert">QLoRA requires CUDA. Choose a supported GPU or switch to LoRA.</p>}
    {incompatible&&<p role="alert">Metal supports supervised LoRA only. Choose another device or update method.</p>}
    {local&&hardware&&<p>Detected · CPU{hardware.cuda?' · NVIDIA CUDA':''}{hardware.mps?' · Apple Metal':''}</p>}
    {metal&&<p>Experimental Metal acceleration uses shared system memory. Start with a short supervised LoRA run. CUDA memory estimates do not apply.</p>}
    {!cpu&&!metal&&valid&&(!local||hardware?.cuda)&&<Memory job={job}/>}
    {local?<><p>Training runs on the studio host. Examples and artifacts stay here.</p>
      <label className="check"><input type="checkbox" checked={offline} onChange={e=>cache(e.target.checked)}/>Offline · use cached or local weights only</label>
      {!offline&&<p>Missing model files may download from Hugging Face.</p>}
      {!!missing.length&&<p role="alert">Missing local dependencies · {missing.join(', ')}. See the local setup in README.</p>}
      <button disabled={blocked||!!missing.length} onClick={start}>Start local training</button>
    </>:<>
      {!portable?<p>Use This computer for registered local weights, or attach them manually in the standalone notebook.</p>:<>
      <p>Kaggle runs privately using your account quota. The notebook contains the training code, settings and all {job.rows.length} examples.</p>
      {<><label>Kaggle username<input value={owner} onChange={e=>account(e.target.value.trim())} placeholder="Your signed-in account"/></label>
      <label className="check"><input type="checkbox" checked={consent} onChange={e=>allow(e.target.checked)}/>Upload this notebook and dataset to Kaggle</label>
      <button disabled={blocked||!support?.kaggle||!consent||!owner} onClick={start}>{running?'Submitting…':'Start on Kaggle'}</button>{!support?.kaggle&&<p>Install the Kaggle CLI and sign in for direct submission, or transfer the notebook manually.</p>}</>}
      </>}
      <button type="submit" className="secondary" form="config" disabled={!valid||!portable||busy||running}>Download Kaggle notebook ↓</button>
    </>}
    <CliCommand job={job} local={local} compute={compute} offline={offline} cpu={cloudCpu} owner={owner} consent={consent} valid={valid&&(local||portable)&&!(cpu&&cuda)&&!incompatible}/>
    {error&&<p role="alert">{error}</p>}
  </>
}

type Remote={checkpoints:number[],id:string,ref:string,status:string,report:string|null,recovered?:number,planned?:number|null}
export function CloudRuns({finished}:{finished:()=>void}){
  const [rows,list]=useState<Remote[]>([])
  const [generation,refreshNow]=useState(0)
  const [error,warn]=useState('')
  const [searching,search]=useState('')
  useEffect(()=>{
    let live=true,timer:number
    async function refresh(){
      try{
        const jobs=await api<Remote[]>('cloud')
        if(!live)return
        jobs.forEach(j=>observeCloud(j.id,j.status))
        list(jobs)
        const pending=jobs.filter(j=>['submitted','queued','running'].includes(j.status))
        if(pending.length){
          const checks=await Promise.allSettled(pending.map(j=>api('cloud/'+j.id+'/refresh',{})))
          if(!live)return
          const updated=await api<Remote[]>('cloud')
          if(!live)return
          updated.forEach(j=>observeCloud(j.id,j.status))
          list(updated)
          if(updated.some(j=>j.report&&pending.some(p=>p.id===j.id)))finished()
          const failure=checks.find(x=>x.status==='rejected')
          warn(failure?.status==='rejected'?String(failure.reason):'')
        }
      }catch(e){if(live)warn(String(e))}
      if(live)timer=window.setTimeout(refresh,20000)
    }
    refresh()
    return ()=>{live=false;clearTimeout(timer)}
  },[generation])
  return <section><h2>Kaggle runs</h2>
    <p>{rows.length?'Status refreshes while Results is open. Open Kaggle for logs, cancellation and weights.':'Direct submissions will appear here.'}</p>
    {error&&<p role="alert">{error}</p>}
    {rows.map(j=><div key={j.id}><p><a target="_blank" rel="noreferrer" href={'https://www.kaggle.com/code/'+j.ref}>{j.ref}</a> · {j.status}{j.report?' · saved':''}</p><CloudProgress run={j}/>
      {!j.report&&j.status==='failed'&&!j.checkpoints.length&&<button className="secondary" disabled={searching===j.id} onClick={async()=>{
        search(j.id);warn('')
        try{await api('cloud/'+j.id+'/recover',{});refreshNow(n=>n+1)}catch(e){warn(String(e))}finally{search('')}
      }}>{searching===j.id?'Checking Kaggle output…':'Find checkpoints to recover'}</button>}
      {j.status==='failed'&&!j.recovered&&<p>The notebook finished but training crashed. If it saved a checkpoint first, the run can continue from there.</p>}
      {!!j.recovered&&<p>Recovered from a failed run. Its sealed checkpoints passed manifest checks. Full hashes are verified when the continuation starts.</p>}
      {!!j.checkpoints.length&&<Resume id={j.id} cloud planned={j.planned} steps={j.checkpoints} started={()=>refreshNow(n=>n+1)}/>}</div>)}
  </section>
}
