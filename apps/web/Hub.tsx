import {useState} from 'react'
import {api} from './client'

type Match={repo:string,license:string,candidate:boolean,downloads:number}
type Pin={repo:string,license:string,model:string,revision:string,size:number}
export function Hub({choose}:{choose:(model:string)=>void}){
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
  return <div className="hub">
    <h3>Hugging Face Hub</h3>
    <p>Search public GPT-2 models. Only your query and selected repository ID go to the Hub.</p>
    <form onSubmit={e=>{e.preventDefault();request(query)}}>
      <input aria-label="Hub search" placeholder="distilgpt2 or owner/model" required minLength={2} maxLength={100} disabled={busy} value={query} onChange={e=>{edit(e.target.value);list(undefined);show(undefined)}}/>
      <button disabled={busy}>{busy?'Checking Hub…':'Search Hub'}</button>
    </form>
    {query.includes('/')&&<button className="secondary" disabled={busy} onClick={()=>request(query,true)}>Inspect exact repository</button>}
    {error&&<p role="alert">{error}</p>}
    {pin&&<div className="pin"><strong>{pin.repo}</strong><pre>{pin.revision}</pre>
      <p>{(pin.size/1e6).toFixed(1)} MB · License {pin.license}</p>
      <p>Review the <a href={'https://huggingface.co/'+pin.repo+'/tree/'+pin.revision} target="_blank" rel="noreferrer">source and license</a>. The training worker downloads this revision and verifies compatibility.</p>
      <button onClick={()=>choose(pin.model)}>Use pinned revision →</button></div>}
    {matches?.length===0&&<p>No public GPT-2 matches found.</p>}
    {matches?.map(m=><button className="model" disabled={busy||!m.candidate} key={m.repo} onClick={()=>request(m.repo,true)}>
      {m.repo}<br/><small>{m.candidate?'Inspect':'Missing required files'} · {m.license} · {m.downloads} downloads</small>
    </button>)}
  </div>
}
