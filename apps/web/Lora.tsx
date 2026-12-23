import {QWEN,type Spec} from './client'

const llama=(model:string)=>model==='smollm2'||model===QWEN
// Same order and defaults as layers() in gradienttensor/core.py, which checks every job.
const parts=(model:string):[string,string][]=>llama(model)?
  [['q_proj','Query'],['k_proj','Key'],['v_proj','Value'],['o_proj','Attention output'],['gate_proj','MLP gate'],['up_proj','MLP input'],['down_proj','MLP output']]:
  [['c_attn','Query, key and value'],['attn.c_proj','Attention output'],['mlp.c_fc','MLP input'],['mlp.c_proj','MLP output']]
const usual=(model:string)=>llama(model)?['q_proj','v_proj']:['c_attn']

/** Layer names differ between model families, so a choice made for one cannot carry over to the other. */
export const withModel=(spec:Spec,model:string):Spec=>({...spec,model,targets:llama(model)===llama(spec.model)?spec.targets:null})

export function passes(spec:Spec,train:number){
  const groups=spec.accumulation??1
  // GRPO ends each pass with a smaller update when the prompts do not divide evenly.
  return spec.objective==='grpo'?spec.steps/Math.ceil(train/groups):spec.steps*groups/train
}

export function Lora({spec,set}:{spec:Spec,set:(s:Spec)=>void}){
  const chosen=spec.targets??usual(spec.model)
  const rl=spec.objective==='grpo'
  const number=(n:number|undefined)=>n===undefined||Number.isNaN(n)?'':n
  return <>
    <h3>LoRA details</h3>
    <div className="grid">
      <label>LoRA alpha<input type="number" min="1" max="256" step="1" placeholder={Number.isFinite(spec.rank)?`${2*spec.rank} · twice the rank`:'Twice the rank'}
        value={spec.alpha??''} onChange={e=>set({...spec,alpha:e.target.value===''?null:e.target.valueAsNumber})}/></label>
      <label>LoRA dropout<input required type="number" min="0" max="0.5" step="any"
        value={number(spec.dropout??0)} onChange={e=>set({...spec,dropout:e.target.valueAsNumber})}/></label>
      <label>{rl?'Prompt groups per update':'Examples per update'}<input required type="number" min="1" max="16" step="1"
        value={number(spec.accumulation??1)} onChange={e=>set({...spec,accumulation:e.target.valueAsNumber})}/></label>
    </div>
    <fieldset><legend>Layers to adapt</legend>
      {parts(spec.model).map(([name,title])=><label className="check" key={name}><input type="checkbox" checked={chosen.includes(name)}
        disabled={chosen.length===1&&chosen[0]===name}
        onChange={e=>set({...spec,targets:e.target.checked?[...chosen,name]:chosen.filter(x=>x!==name)})}/>{title} · {name}</label>)}
    </fieldset>
    {(spec.accumulation??1)>1&&<p>Gradients are averaged over {spec.accumulation} {rl?'prompt groups':'examples'} before each update. Memory use stays about the same, and each update takes about {spec.accumulation} times as long.</p>}
  </>
}
