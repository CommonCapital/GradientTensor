import {useState} from 'react'
import {api,type Pair} from './client'

type Upload={text:string,format:string,columns:string[],count:number}
export type Dataset={name:string,rows:Pair[],duplicates:number,similar?:number}
export type Manifest={id:string,counts:Record<string,number>,preview:Record<string,Pair[]>,longest:number}

export function Data({apply,samples}:{apply:(d:Dataset)=>void,samples:Dataset[]}){
  const [file,set]=useState<Upload>()
  const [name,title]=useState('')
  const [prompt,question]=useState('')
  const [completion,answer]=useState('')
  const [error,warn]=useState('')
  const [busy,lock]=useState(false)
  return <section>
    <h2>Import examples</h2>
    <p>Use 10–5,000 records with text in both selected columns. Files stay on the local server during preview.</p>
    <label>CSV or JSONL<input type="file" disabled={busy} accept=".csv,.jsonl" onChange={async e=>{
      const f=e.target.files?.[0]
      if(!f)return
      lock(true);set(undefined);warn('')
      try{
        if(f.size>6000000)throw Error('Choose a file under 6 MB')
        const input={text:await f.text(),format:f.name.toLowerCase().endsWith('.csv')?'csv':'jsonl'}
        const data=await api<{columns:string[],count:number}>('datasets',input)
        set({...input,...data});title(f.name)
        question(data.columns.includes('prompt')?'prompt':data.columns[0])
        answer(data.columns.includes('completion')?'completion':data.columns[1])
      }catch(err){warn(String(err))}finally{lock(false)}
    }}/></label>
    {file&&<>
      <p>{name} · {file.count} records</p>
      <div className="grid">{['Prompt','Completion'].map((label,i)=>
        <label key={label}>{label}<select value={i?completion:prompt} onChange={e=>(i?answer:question)(e.target.value)}>
        {file.columns.map(c=><option key={c}>{c}</option>)}</select></label>)}</div>
      <button disabled={busy||prompt===completion} onClick={async()=>{
        lock(true)
        try{
          const result=await api<Omit<Dataset,'name'>>('datasets',{text:file.text,format:file.format,prompt,completion})
          apply({...result,name});warn('');set(undefined)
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
    <p>{data.duplicates} duplicates removed{data.similar?` · ${data.similar} near-duplicates removed`:''} · Longest example {manifest.longest} characters</p>
    <nav>{['train','validation','test'].map(k=><button key={k} aria-pressed={split===k} onClick={()=>choose(k)}>{k} · {manifest.counts[k]}</button>)}</nav>
    <table><thead><tr><th>Prompt</th><th>Completion</th></tr></thead>
    <tbody>{manifest.preview[split].map(r=><tr key={r.prompt}><td>{r.prompt}</td><td>{r.completion}</td></tr>)}</tbody></table>
    <p>First five examples at most.</p>
    <small>SHA-256 · {manifest.id.slice(0,16)}</small>
  </section>
}
