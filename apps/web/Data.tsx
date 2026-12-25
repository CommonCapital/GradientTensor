import {useState} from 'react'
import {api,send,transcript,type Pair} from './client'

type Upload={text:string,format:string,columns:string[],count:number,chat:string[],total:number,dropped:string[]}
export type Dataset={name:string,rows:Pair[],duplicates:number,similar?:number,skipped?:number,problems?:string[],read?:{count:number,total:number}}
export type Manifest={id:string,counts:Record<string,number>,preview:Record<string,Pair[]>,longest:number,conversations:number}

const count=(n:number,what:string)=>`${n.toLocaleString('en')} ${what}${n===1?'':'s'}`

async function read(f:File){
  const kind=f.name.toLowerCase().split('.').pop()
  if(kind==='parquet'){
    if(f.size>100000000)throw Error('Choose a Parquet file under 100 MB')
    return {format:'jsonl',...await send<{text:string,total:number,dropped:string[]}>('datasets/parquet',f,'application/octet-stream')}
  }
  if(f.size>20000000)throw Error('Choose a file under 20 MB')
  return {text:await f.text(),format:kind==='csv'?'csv':'jsonl',total:0,dropped:[]}
}

export function Data({apply,samples}:{apply:(d:Dataset)=>void,samples:Dataset[]}){
  const [file,set]=useState<Upload>()
  const [name,title]=useState('')
  const [prompt,question]=useState('')
  const [completion,answer]=useState('')
  const [messages,converse]=useState('')
  const [skip,allow]=useState(false)
  const [error,warn]=useState('')
  const [busy,lock]=useState(false)
  return <section>
    <h2>Import examples</h2>
    <p>Use 10–5,000 records: a prompt and an answer in separate columns, or whole conversations in one column. Files stay on the local server during preview.</p>
    <label>CSV, JSONL or Parquet<input type="file" disabled={busy} accept=".csv,.jsonl,.parquet" onChange={async e=>{
      const f=e.target.files?.[0]
      if(!f)return
      lock(true);set(undefined);warn('')
      try{
        const input=await read(f)
        const data=await api<{columns:string[],count:number,chat:string[]}>('datasets',{text:input.text,format:input.format})
        set({...input,...data});title(f.name);allow(false)
        question(data.columns.includes('prompt')?'prompt':data.columns[0])
        answer(data.columns.includes('completion')?'completion':data.columns[1]??'')
        converse(data.chat[0]??'')
      }catch(err){warn(String(err))}finally{lock(false)}
    }}/></label>
    {busy&&<p role="status">Reading…</p>}
    {file&&<>
      <p>{name} · {count(file.count,'record')}</p>
      {file.total>file.count&&<p>This file has {count(file.total,'record')}. Only the first {file.count.toLocaleString('en')} were read. If the file is sorted, shuffle it first.</p>}
      {file.dropped.length>0&&<p>Columns with images, audio or other binary data were left out: {file.dropped.join(', ')}.</p>}
      {file.chat.length>0&&file.columns.length>1&&<label>Data layout<select aria-label="Data layout" value={messages?'chat':'pair'} onChange={e=>converse(e.target.value==='chat'?file.chat[0]:'')}>
        <option value="chat">Conversations in one column</option><option value="pair">Prompt and completion columns</option></select></label>}
      {messages?<><label>Conversation<select aria-label="Conversation" value={messages} onChange={e=>converse(e.target.value)}>
        {file.chat.map(c=><option key={c}>{c}</option>)}</select></label>
        <p>Each conversation is one example. Training uses every assistant reply. Scoring uses the last one, with the earlier messages as context. Conversations with several turns or a system message need a chat model, such as Qwen2.5.</p></>:
      <div className="grid">{['Prompt','Completion'].map((label,i)=>
        <label key={label}>{label}<select value={i?completion:prompt} onChange={e=>(i?answer:question)(e.target.value)}>
        {file.columns.map(c=><option key={c}>{c}</option>)}</select></label>)}</div>}
      <label className="check"><input type="checkbox" checked={skip} onChange={e=>allow(e.target.checked)}/>Skip records that cannot be used</label>
      <button disabled={busy||!messages&&prompt===completion} onClick={async()=>{
        lock(true)
        try{
          const result=await api<Omit<Dataset,'name'>>('datasets',{text:file.text,format:file.format,skip,...(messages?{messages}:{prompt,completion})})
          apply({...result,name,read:file.total>file.count?{count:file.count,total:file.total}:undefined});warn('');set(undefined)
        }catch(err){warn(String(err))}finally{lock(false)}
      }}>Apply mapping</button></>}
    {error&&<p role="alert">{error}</p>}
    <h3>Sample datasets</h3>
    {samples.map(d=><button className="secondary" key={d.name} disabled={busy} onClick={()=>{apply(d);set(undefined);warn('')}}>{d.name} · {d.rows.length} rows</button>)}
  </section>
}

export function Preview({data,manifest}:{data:Dataset,manifest:Manifest}){
  const [split,choose]=useState('train')
  return <section><small>ACTIVE DATASET</small><h2>{data.name}</h2>
    <p>{count(data.duplicates,'duplicate')} removed{data.similar?` · ${count(data.similar,'near-duplicate')} removed`:''}{data.skipped?` · ${count(data.skipped,'record')} skipped`:''}{manifest.conversations?` · ${count(manifest.conversations,'conversation')} with earlier messages`:''} · Longest example {manifest.longest.toLocaleString('en')} characters</p>
    {data.read&&<p>From the first {data.read.count.toLocaleString('en')} of {count(data.read.total,'record')}.</p>}
    {!!data.problems?.length&&<details><summary>Why records were skipped</summary><pre>{data.problems.join('\n')}</pre></details>}
    <nav>{['train','validation','test'].map(k=><button key={k} aria-pressed={split===k} onClick={()=>choose(k)}>{k} · {manifest.counts[k]}</button>)}</nav>
    <table><thead><tr><th>Prompt</th><th>Completion</th></tr></thead>
    <tbody>{manifest.preview[split].map((r,i)=><tr key={i}><td>{transcript(r.prompt,r.history)}</td><td>{r.completion}</td></tr>)}</tbody></table>
    <p>First five examples at most.</p>
    <small>SHA-256 · {manifest.id.slice(0,16)}</small>
  </section>
}
