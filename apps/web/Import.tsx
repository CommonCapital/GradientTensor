import {useState} from 'react'
import {api} from './client'

export function Import({done}:{done:(id:string)=>Promise<void>}){
  const [path,edit]=useState('')
  const [busy,lock]=useState(false)
  const [error,warn]=useState('')
  return <div className="hub">
    <h3>Import from this computer</h3>
    <p>Choose a folder with a Llama-style, Qwen2, Qwen3, Mistral, hybrid Nemotron, Gemma 3 (270M or 1B) or GPT-2 model: config.json, tokenizer.json and safetensors weights in one or several files. The studio copies and checks the files. Nothing is uploaded.</p>
    <form onSubmit={async e=>{
      e.preventDefault();lock(true);warn('')
      try{await done((await api<{id:string}>('models',{path:path.trim()})).id);edit('')}
      catch(err){warn(String(err))}finally{lock(false)}
    }}>
      <input aria-label="Model folder" placeholder="/Users/you/models/my-model" required maxLength={1000} disabled={busy} value={path} onChange={e=>edit(e.target.value)}/>
      <button disabled={busy}>{busy?'Checking and copying…':'Import model'}</button>
    </form>
    {error&&<p role="alert">{error}</p>}
  </div>
}
