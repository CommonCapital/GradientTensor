import {useState} from 'react'
import {api} from './client'

export function Resume({id,steps,planned,cloud=false,started}:{id:string,steps:number[],planned?:number|null,cloud?:boolean,started:(id:string)=>void}){
  const available=steps.filter(n=>n<1000)
  const [step,choose]=useState(available[0])
  const [total,target]=useState(planned&&planned>available[0]?planned:Math.min(1000,available[0]+25))
  const [busy,lock]=useState(false)
  const [error,warn]=useState('')
  const [consent,allow]=useState(false)
  if(!available.length)return null
  return <details><summary>Resume from checkpoint</summary>
    <p>Creates a new run on the same device type from the selected checkpoint. SFT and GRPO restore adapter weights, optimizer, random state and data position. The original run stays unchanged.</p>
    <label>Checkpoint<select aria-label="Checkpoint" value={step} onChange={e=>choose(Number(e.target.value))}>
      {available.map(n=><option key={n} value={n}>Step {n}</option>)}</select></label>
    <label>Target total steps<input type="number" min={step+1} max={1000} value={total||''} onChange={e=>target(Number(e.target.value))}/></label>
    {total>step&&<p>{total===planned?'Original target · ':''}{total-step} more updates · {cloud?'Kaggle':'This computer'}</p>}
    {cloud&&<label className="check"><input type="checkbox" checked={consent} onChange={e=>allow(e.target.checked)}/>Retrieve the original job and send its examples to a new private Kaggle notebook with the previous output attached.</label>}
    <button disabled={busy||!Number.isInteger(total)||total<=step||total>1000||(cloud&&!consent)} onClick={async()=>{
      lock(true);warn('')
      try{
        const child=await api<string>((cloud?'cloud/':'jobs/')+id+'/resume',cloud?{step,total,consent}:{step,total})
        allow(false);started(child)
      }catch(e){warn(String(e))}finally{lock(false)}
    }}>{busy?'Preparing…':cloud?'Resume on Kaggle':'Resume locally'}</button>
    {error&&<p role="alert">{error}</p>}
  </details>
}
