import {useEffect,useState} from 'react'
import {api,type Pair,type Reward} from './client'

type Parts={total:number,correctness:number,format:number}
type Template=Reward['template']
type About={name:string,rule:string,data:string,tokens:number,min:number,reference:string,candidate:string,accepts:(s:string)=>boolean}
// The scorer itself is gradienttensor/rewards.py. This only fills in the form.
const templates:Record<Template,About>={
  'math-v1':{name:'Numeric answer · v1',tokens:1,min:1,reference:'3',candidate:'4',accepts:s=>/^[+-]?\d+(\.\d+)?$/.test(s),
    rule:'Accept a single signed decimal number. Score exact numeric equality.',
    data:'References must be single numbers.'},
  'json-v1':{name:'Flat JSON object · v1',tokens:24,min:4,reference:'{"answer":3}',candidate:'{"answer":4}',accepts:s=>s.startsWith('{'),
    rule:'Match the reference keys and value types, then score the fraction of correct fields. Nested objects and arrays are excluded.',
    data:'References must be flat JSON objects.'},
  'label-v1':{name:'Exact label · v1',tokens:8,min:1,reference:'positive',candidate:'Positive.',accepts:s=>!!s&&s.length<=100&&!s.includes('\n'),
    rule:'Correct when the answer is the reference label, ignoring capital letters and a final period. Format is met when the answer is spelled exactly like one of the labels in your dataset.',
    data:'References must be short labels, with 2 to 50 different ones in the dataset.'},
  'choice-v1':{name:'Multiple choice · v1',tokens:4,min:1,reference:'B',candidate:'(B)',accepts:s=>/^\(?[A-Za-z][).:]?$/.test(s),
    rule:'Correct when the answer is the right letter, alone or followed by its option text, such as “B) Paris”. Format is met when it is written exactly like the reference. More than one letter scores zero.',
    data:'References must be one letter, such as B, B. or (B). Put the options in the prompt.'},
  'answer-v1':{name:'Final answer after reasoning · v1',tokens:192,min:16,reference:'42',candidate:'6 boxes of 7 is 6 × 7 = 42.\nAnswer: 42',accepts:s=>/^[+-]?\d+(\.\d+)?$/.test(s)||/(^|\n)(Answer:|####) *[+-]?[\d,.]+$/.test(s),
    rule:'The model can reason first. Correct when its final number equals the reference. Format is met by one last line such as “Answer: 42” or “#### 42”. Without that line, the last number in the text counts.',
    data:'References can be plain numbers, or worked solutions that end with such a line. Ask for the final line in your prompts.'},
}
export type Example={name:string,rows:Pair[]}

export function Rewards({config,change,start,use,rows,examples,load,reasoning}:{config:Reward,change:(r:Reward)=>void,start:()=>void,use:()=>void,
  rows:Pair[],examples:Partial<Record<Template,Example>>,load:(d:Example)=>void,reasoning:string}){
  const about=templates[config.template]
  const first=rows[0].completion.trim()
  const [target,expected]=useState(about.accepts(first)?first:about.reference)
  const [candidate,answer]=useState(about.candidate)
  const [parts,show]=useState<Parts>()
  const [error,warn]=useState('')

  useEffect(()=>{
    let live=true
    show(undefined);warn('')
    const timeout=setTimeout(()=>{
      // Training takes the labels from the dataset. The preview does the same, plus the reference typed here.
      const labels=config.template==='label-v1'?[...new Set([...rows.map(r=>r.completion.trim()),target.trim()])]:[]
      const reward=labels.length>1&&labels.length<=50?{...config,labels}:config
      api<Parts>('rewards/preview',{reward,reference:target,candidate}).then(x=>{
        if(live)show(x)
      }).catch(e=>{if(live)warn(e.message)})
    },220)
    return ()=>{live=false;clearTimeout(timeout)}
  },[config,target,candidate,rows])
  const example=examples[config.template]
  const asks=rows.every(r=>/Answer:|####/.test(r.prompt))
  return <article><section><h2>Reward design</h2>
    <label>Template<select aria-label="Template" value={config.template} onChange={e=>{
      const id=e.target.value as Template,next=templates[id]
      change({...config,template:id,tokens:next.tokens})
      expected(next.accepts(first)?first:next.reference);answer(next.candidate)
    }}>
      {Object.entries(templates).map(([id,t])=><option key={id} value={id}>{t.name}</option>)}
      <option disabled>Code tests · requires sandbox</option>
    </select></label>
    <p>{about.rule}</p><p>{about.data}</p>
    {example&&<button className="secondary" onClick={()=>{load(example);const r=example.rows[0].completion.trim();expected(r)}}>Load example data · {example.rows.length} {example.name.toLowerCase()} rows</button>}
    {config.template==='answer-v1'&&!asks&&<button className="secondary" onClick={()=>load({name:'',rows:rows.map(r=>/Answer:|####/.test(r.prompt)?r:{...r,prompt:r.prompt+'\n\n'+reasoning})})}>Ask for the final line in every prompt</button>}
    <form id="reward"><div className="grid">
    {([['correctness','Correctness weight',.001,10],['format','Format weight',0,10],['group','Responses per prompt',2,8],['tokens','Generation tokens',about.min,256],['temperature','Temperature',.051,2]] as const).map(([k,name,min,max])=>
      <label key={k}>{name}<input type="number" required min={min} max={max} step={k==='tokens'||k==='group'?1:'any'} value={Number.isNaN(config[k])?'':config[k]} onChange={e=>change({...config,[k]:e.target.valueAsNumber})}/></label>)}
    </div></form>
    {config.template==='answer-v1'&&<p>Reasoning needs a chat model such as Qwen2.5 and a GPU. Long answers make each update slower and use more memory.</p>}
    <p>Applying uses LoRA with the selected Qwen2.5 or imported Llama or Qwen2 model, otherwise DistilGPT2, and keeps the current learning rate. GRPO samples one group per update without a KL penalty.</p>
    <button onClick={()=>{if((document.getElementById('reward') as HTMLFormElement).reportValidity())use()}}>Use GRPO with active dataset →</button>
    <button className="secondary" onClick={start}>Load counting preset · replaces settings and data</button>
  </section><section><small>LIVE PREVIEW</small><h2>Score a response</h2>
    <p>Preview edits leave your training examples unchanged.</p>
    <label>Reference<textarea aria-label="Reference" rows={2} value={target} onChange={e=>expected(e.target.value)}/></label>
    <label>Candidate<textarea aria-label="Candidate" rows={5} value={candidate} onChange={e=>answer(e.target.value)}/></label>
    {error&&<p role="alert">{error}</p>}
    {parts&&<div className="stats" aria-live="polite">
      <div><strong>{parts.correctness.toFixed(2)}</strong>Correct</div>
      <div><strong>{parts.format.toFixed(2)}</strong>Format</div>
      <div><strong>{parts.total.toFixed(3)}</strong>Reward</div>
    </div>}
    <p>The reward is a weighted average. Groups with identical scores have no relative learning signal.</p>
    <p>Allow enough tokens to generate each answer.</p>
  </section></article>
}
