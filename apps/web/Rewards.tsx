import {useEffect,useState} from 'react'
import {api,type Reward} from './client'

type Parts={total:number,correctness:number,format:number}
export function Rewards({config,change,start,use,reference}:{config:Reward,change:(r:Reward)=>void,start:()=>void,use:()=>void,reference:string}){
  const initial=config.template==='math-v1'?(/^[+-]?\d+(\.\d+)?$/.test(reference)?reference:'3'):(reference.startsWith('{')?reference:'{"answer":3}')
  const [target,expected]=useState(initial)
  const [candidate,answer]=useState('4')
  const [parts,show]=useState<Parts>()
  const [error,warn]=useState('')

  useEffect(()=>{
    let live=true
    show(undefined);warn('')
    const timeout=setTimeout(()=>{
      api<Parts>('rewards/preview',{reward:config,reference:target,candidate}).then(x=>{
        if(live)show(x)
      }).catch(e=>{if(live)warn(e.message)})
    },220)
    return ()=>{live=false;clearTimeout(timeout)}
  },[config,target,candidate])
  const math=config.template==='math-v1'
  return <article><section><h2>Reward design</h2>
    <label>Template<select aria-label="Template" value={config.template} onChange={e=>{
      const numeric=e.target.value==='math-v1'
      change({...config,template:numeric?'math-v1':'json-v1',tokens:numeric?1:24})
      expected(numeric?'3':'{"answer":3}');answer(numeric?'4':'{"answer":4}')
    }}>
      <option value="math-v1">Numeric answer · v1</option>
      <option value="json-v1">Flat JSON object · v1</option>
      <option disabled>Code tests · requires sandbox</option>
    </select></label>
    <p>{math?'Accept a single signed decimal number. Score exact numeric equality.':'Match the reference keys and value types, then score the fraction of correct fields. Nested objects and arrays are excluded.'}</p>
    <form id="reward"><div className="grid">
    {([['correctness','Correctness weight',.001,10],['format','Format weight',0,10],['group','Responses per prompt',2,8],['tokens','Generation tokens',math?1:4,32],['temperature','Temperature',.051,2]] as const).map(([k,name,min,max])=>
      <label key={k}>{name}<input type="number" required min={min} max={max} step={k==='tokens'||k==='group'?1:'any'} value={Number.isNaN(config[k])?'':config[k]} onChange={e=>change({...config,[k]:e.target.valueAsNumber})}/></label>)}
    </div></form>
    <p>Applying uses LoRA with the selected Qwen2.5 or imported Llama or Qwen2 model, otherwise DistilGPT2, and keeps the current learning rate. GRPO samples one group per update without a KL penalty.</p>
    <button onClick={()=>{if((document.getElementById('reward') as HTMLFormElement).reportValidity())use()}}>Use GRPO with active dataset →</button>
    <button className="secondary" onClick={start}>Load counting preset · replaces settings and data</button>
  </section><section><small>LIVE PREVIEW</small><h2>Score a response</h2>
    <p>Preview edits leave your training examples unchanged.</p>
    <label>Reference<input value={target} onChange={e=>expected(e.target.value)}/></label>
    <label>Candidate<input value={candidate} onChange={e=>answer(e.target.value)}/></label>
    {error&&<p role="alert">{error}</p>}
    {parts&&<div className="stats" aria-live="polite">
      <div><strong>{parts.correctness.toFixed(2)}</strong>Correct</div>
      <div><strong>{parts.format.toFixed(2)}</strong>Format</div>
      <div><strong>{parts.total.toFixed(3)}</strong>Reward</div>
    </div>}
    <p>The reward is a weighted average. Groups with identical scores have no relative learning signal.</p>
    <p>Use numeric or JSON completions as references. Allow enough tokens to generate each answer.</p>
  </section></article>
}
