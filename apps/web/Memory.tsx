import {useEffect,useState} from 'react'
import {api,type Spec} from './client'

type Plan={base_bytes:number,adapter_bytes:number,workspace_bytes:number,planned_bytes:number,copies?:number,state_bytes?:number,margin_bytes?:number,reduced_bytes?:number}
export const mib=(n:number)=>(n/1048576).toFixed(1)+' MiB'

export function Memory({job}:{job:Spec}){
  const [plan,set]=useState<Plan|null>(null)
  const [message,warn]=useState('')
  const [budget,change]=useState(8)
  const payload=JSON.stringify(job)
  useEffect(()=>{
    let live=true
    set(null);warn('')
    const timer=setTimeout(()=>{
      api<Plan|null>('memory',JSON.parse(payload)).then(x=>{
        if(live){set(x);if(!x)warn('No estimate available for this snapshot.')}
      }).catch(e=>{if(live)warn(e.message)})
    },250)
    return ()=>{live=false;clearTimeout(timer)}
  },[payload])
  if(!plan)return <p>{message||'Estimating memory…'}</p>
  return <div className="memory">
    <h3>GPU memory estimate · {mib(plan.planned_bytes)}</h3>
    <label>Available GPU memory (GiB)<input type="number" min="0" step=".5" value={budget} onChange={e=>change(Number(e.target.value))}/></label>
    <progress max={Math.max(1,budget*2**30)} value={plan.planned_bytes}/>
    {(plan.reduced_bytes&&plan.planned_bytes>.9*budget*2**30)?plan.reduced_bytes>budget*2**30?
      <p role="alert">Estimate exceeds your budget even in memory-saving mode ({mib(plan.reduced_bytes)}). Try a smaller model or group.</p>:
      <p>This run will use memory-saving mode, estimated at {mib(plan.reduced_bytes)}. Steps take a little longer and results are the same.</p>:
      plan.planned_bytes>budget*2**30&&<p role="alert">Estimate exceeds your budget. Try a smaller model or group.</p>}
    <details><summary>Estimate breakdown</summary>
      <p>{plan.copies===1?'Base':'Base × 2 for reload verification'} · {mib((plan.copies??2)*plan.base_bytes)}<br/>
      Adapter, gradients and optimizer · {mib(plan.adapter_bytes)}<br/>
      Full context workspace · {mib(plan.workspace_bytes)}<br/>Extra allowance · 256 MiB{plan.state_bytes?<><br/>States while writing answers · {mib(plan.state_bytes)}</>:null}{plan.margin_bytes?<><br/>Safety margin for large models · {mib(plan.margin_bytes)}</>:null}</p>
      <p>Approximate only. CUDA context, other processes and allocator fragmentation can increase use.</p>
    </details>
  </div>
}
