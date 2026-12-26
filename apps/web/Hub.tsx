import {useState} from 'react'
import {api} from './client'

type Match={repo:string,license:string,candidate:boolean,reason:string,downloads:number}
type Pin={repo:string,license:string,model:string|null,revision:string,size:number}
export function Hub({choose}:{choose:(model:string)=>Promise<void>}){
  const [query,edit]=useState('')
  const [matches,list]=useState<Match[]>()
  const [pin,show]=useState<Pin>()
  const [busy,lock]=useState(false)
  const [error,warn]=useState('')
  async function request(q:string,select=false){
    lock(true);warn('');show(undefined)
    try{
      if(select)show(await api<Pin>('hub/resolve?q='+encodeURIComponent(q)))
      else list(await api<Match[]>('hub/search?q='+encodeURIComponent(q)))
    }catch(e){warn(String(e))}finally{lock(false)}
  }
  async function use(p:Pin){
    lock(true);warn('')
    // GPT-2 snapshots are checked by the worker. Others are checked now, from their small files only.
    try{await choose(p.model??(await api<{id:string}>('hub',{repo:p.repo,revision:p.revision})).id)}
    catch(e){warn(String(e))}finally{lock(false)}
  }
  return <div className="hub">
    <h3>Hugging Face Hub</h3>
    <p>Search public GPT-2, Llama-style, Qwen, Mistral, Nemotron (up to 9B) and Gemma 3 (270M and 1B) models of up to 20 GB. Only your query and selected repository ID go to the Hub.</p>
    <form onSubmit={e=>{e.preventDefault();request(query)}}>
      <input aria-label="Hub search" placeholder="Qwen2.5-7B-Instruct or owner/model" required minLength={2} maxLength={100} disabled={busy} value={query} onChange={e=>{edit(e.target.value);list(undefined);show(undefined)}}/>
      <button disabled={busy}>{busy?'Checking Hub…':'Search Hub'}</button>
    </form>
    {query.includes('/')&&<button className="secondary" disabled={busy} onClick={()=>request(query,true)}>Inspect exact repository</button>}
    {error&&<p role="alert">{error}</p>}
    {pin&&<div className="pin"><strong>{pin.repo}</strong><pre>{pin.revision}</pre>
      <p>{pin.size>1e9?(pin.size/1e9).toFixed(1)+' GB':(pin.size/1e6).toFixed(1)+' MB'} · License {pin.license}</p>
      <p>Review the <a href={'https://huggingface.co/'+pin.repo+'/tree/'+pin.revision} target="_blank" rel="noreferrer">source and license</a>. {pin.model?'The training worker downloads this revision and verifies compatibility.':'Adding it downloads only its small files to this computer (up to about 40 MB) and checks them. The weights are downloaded where the model is trained.'}</p>
      <button disabled={busy} onClick={()=>use(pin)}>{pin.model?'Use pinned revision →':busy?'Checking model…':'Add model →'}</button></div>}
    {matches?.length===0&&<p>No public matches found.</p>}
    {matches?.map(m=><button className="model" disabled={busy||!m.candidate} key={m.repo} onClick={()=>request(m.repo,true)}>
      {m.repo}<br/><small>{m.candidate?'Inspect':m.reason} · {m.license} · {m.downloads} downloads</small>
    </button>)}
  </div>
}
