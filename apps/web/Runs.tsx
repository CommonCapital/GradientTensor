import {Line} from './Line'
import {LocalProgress} from './RunProgress'
import {Resume} from './Resume'
import {useState,useEffect,useRef} from 'react'
import {api,type Job,type Run} from './client'
export function Runs({finished}:{finished:()=>void}){
  const previous=useRef<string[]>([])
  const [jobs,list]=useState<Job[]>([])
  const [id,select]=useState('')
  const [run,show]=useState<Run>()
  const [error,warn]=useState('')
  useEffect(()=>{
    let live=true
    async function refresh(){
      try{
        const rows=await api<Job[]>('jobs')
        if(!live)return
        if(rows.some(j=>j.status==='completed'&&previous.current.includes(j.id)))finished()
        previous.current=rows.filter(j=>['preparing','running'].includes(j.status)).map(j=>j.id)
        list(rows)
        if(id){
          const result=await api<Run>('jobs/'+id)
          if(live)show(result)
        }else if(rows.length)select(rows[0].id)
      }catch(e){if(live)warn(String(e))}
    }
    refresh()
    const timer=setInterval(refresh,2500)
    return ()=>{live=false;clearInterval(timer)}
  },[id])
  const losses=run?.events.flatMap(e=>e.loss===undefined?[]:[e.loss])??[]
  const peak=Math.max(1,...losses)
  return <section>{error&&<p role="alert">{error}</p>}<h2>Local runs</h2>
    {!jobs.length?<p>No local runs yet.</p>:
    <select value={id} onChange={e=>{show(undefined);select(e.target.value)}}>{jobs.map(j=><option key={j.id} value={j.id}>{j.id.slice(0,10)} · {j.status}</option>)}</select>}
    {run&&<><LocalProgress run={run}/><p>{run.detail}</p>
      {run.events[0]?.device&&<small>DEVICE · {run.events[0].device.toUpperCase()}</small>}
      {losses.length>0&&<><small>TRAINING LOSS · {losses.at(-1)?.toFixed(4)}</small>
      <Line key={run.id} height={160} label="Training loss by step" points={losses.map((v,i)=>[i*398/Math.max(1,losses.length-1),155-v/peak*150])}/></>}
      {['preparing','running'].includes(run.status)&&<button onClick={()=>api('jobs/'+run.id+'/cancel',{}).catch(e=>warn(e.message))}>Cancel run</button>}
      {!!run.checkpoints.length&&<Resume key={run.id} id={run.id} steps={run.checkpoints} started={child=>{show(undefined);select(child)}}/>}
      {run.report&&<><h3>Validation loss</h3>{run.report.before.loss.toFixed(4)} → {run.report.after.loss.toFixed(4)}<pre>{run.path}</pre></>}
    </>}
    </section>
}
