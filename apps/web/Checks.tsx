import {useEffect,useState} from 'react'
import {api,modelName,transcript,type Pair,type Spec} from './client'
import type {Dataset} from './Data'

type Side=Pair&{split:string}
type Tokens={status:'download'|'library'|'chat'}|{status:'ready',limit:number,longest:number,median:number,width:number,bins:number[],budget:number,over:number,unreachable:number,too_long:string[]}
export type Report={total:number,similar:number,remaining:number,partial:boolean,conflicts:number,leaks:{validation:number,test:number},examples:{first:Side,second:Side}[],tokens:Tokens}
type State={report?:Report,error:string,again:()=>void}

const some=(n:number,what:string)=>`${n} ${what}${n===1?'':'s'}`

export function useChecks(job:Spec|undefined):State{
  const [report,set]=useState<Report>()
  const [error,warn]=useState('')
  const [version,bump]=useState(0)
  const tokens=job?.objective==='grpo'?job.reward?.tokens??null:null
  const final=job?.objective==='grpo'&&job.reward?.template==='answer-v1'
  useEffect(()=>{
    if(!job)return
    let live=true
    set(undefined);warn('')
    api<Report>('checks',{rows:job.rows,model:job.model,objective:job.objective,tokens,final})
      .then(r=>{if(live)set(r)}).catch(e=>{if(live)warn(String(e))})
    return ()=>{live=false}
  },[job?.rows,job?.model,job?.objective,tokens,final,version])
  return {report,error,again:()=>bump(x=>x+1)}
}

export const overLimit=(r?:Report)=>r?.tokens.status==='ready'?r.tokens.over:0

/** Problems worth repeating next to the start button. */
export function Alerts({report}:{report?:Report}){
  if(!report)return null
  const t=report.tokens
  return <>
    {t.status==='chat'&&<p role="alert">This dataset has conversations, which need a chat model. Select one in Models, such as Qwen2.5-0.5B Instruct.</p>}
    {t.status==='ready'&&t.over>0&&<p role="alert">{some(t.over,'example')} exceed{t.over===1?'s':''} the {t.limit}-token limit. Shorten or remove {t.over===1?'it':'them'} before training.</p>}
    {report.leaks.test>0&&<p role="alert">{some(report.leaks.test,'test example')} closely match{report.leaks.test===1?'es':''} a training prompt. Test scores may be too high. See Datasets.</p>}
  </>
}

function Histogram({t}:{t:Extract<Tokens,{status:'ready'}>}){
  const top=Math.max(...t.bins),slot=400/t.bins.length
  return <><svg viewBox="0 0 400 100" role="img" aria-label={`Examples by token length. Median ${t.median}, longest ${t.longest}.`}>
    {t.bins.map((n,i)=>{
      const h=n?Math.max(2,n/top*96):0,from=i*t.width+1,to=Math.min(t.longest,(i+1)*t.width)
      return <g key={i}><title>{`${from}–${to} tokens: ${some(n,'example')}`}</title>
        <rect x={i*slot} y="0" width={slot} height="100" fill="transparent"/>
        <rect x={i*slot+1} y={100-h} width={slot-2} height={h} rx={Math.min(4,h/2)} fill={from>t.limit?'var(--danger)':'var(--accent)'}/></g>
    })}</svg>
    <p className="axis"><span>1 token</span><span>{t.longest} tokens</span></p></>
}

export function Checks({data,model,state,apply}:{data:Dataset,model:string,state:State,apply:(d:Dataset)=>void}){
  const [busy,lock]=useState('')
  const [error,warn]=useState('')
  useEffect(()=>warn(''),[data,model])
  const r=state.report
  if(!r)return <section><h2>Data checks</h2>{state.error?<p role="alert">{state.error}</p>:<p>Checking examples…</p>}</section>
  const t=r.tokens
  async function act(name:string,work:()=>Promise<void>){
    lock(name);warn('')
    try{await work()}catch(e){warn(String(e))}finally{lock('')}
  }
  return <section><h2>Data checks</h2>
    <h3>Similar prompts</h3>
    {r.similar===0?<p>No near-duplicates found{r.partial?' before the search limit':''}.</p>:<>
      <p>{some(r.similar,'prompt')} nearly repeat{r.similar===1?'s':''} another one in this dataset.</p>
      {r.leaks.test+r.leaks.validation>0&&<p role="alert">{r.leaks.test} test and {r.leaks.validation} validation examples closely match a training prompt. Scores on them may show memory, not learning.</p>}
      {r.conflicts>0&&<p role="alert">{some(r.conflicts,'similar pair')} {r.conflicts===1?'has':'have'} different answers. Check which is right.</p>}
      <details><summary>Show examples</summary>{r.examples.map((x,i)=><pre key={i}>{[x.first,x.second].map(s=>`${s.split} · ${transcript(s.prompt,s.history)} → ${s.completion}`).join('\n\n')}</pre>)}</details>
      {r.remaining>=10?<><button className="secondary" disabled={!!busy} onClick={()=>act('distinct',async()=>{
        const next=await api<{rows:Pair[],removed:number}>('datasets/distinct',{rows:data.rows})
        apply({...data,rows:next.rows,similar:(data.similar??0)+next.removed})
      })}>{busy==='distinct'?'Removing…':`Keep one of each · ${r.remaining} rows remain`}</button>
      <p>This keeps the first prompt of each group and makes a new split, so scores are not comparable with earlier runs.</p></>:
      <p>Keeping one of each would leave {r.remaining} rows. Training needs at least ten.</p>}</>}
    {r.partial&&<p>The dataset was too repetitive to compare every pair, so there may be more.</p>}
    <h3>Token lengths</h3>
    {t.status==='ready'?<>
      <Histogram t={t}/>
      <p>Median {t.median} · longest {t.longest} · limit {t.limit} for {modelName(model)}. Counts include the answer. Scoring generates up to {t.budget} tokens per answer.</p>
      {t.over>0&&<><p role="alert">{some(t.over,'example')} exceed{t.over===1?'s':''} the limit. Training would stop.</p>
      <details><summary>Show the first ones</summary>{t.too_long.map((p,i)=><pre key={i}>{p}…</pre>)}</details></>}
      {t.unreachable>0&&<p role="alert">{some(t.unreachable,'scored answer')} {t.unreachable===1?'is':'are'} longer than the {t.budget} tokens generated for scoring, so {t.unreachable===1?'it':'they'} can never count as an exact match.</p>}
    </>:t.status==='chat'?<p>{modelName(model)} does not support conversations. Select a chat model in Models, such as Qwen2.5-0.5B Instruct, to count tokens and train.</p>:t.status==='library'?<p>Install the tokenizers package on the studio host to count tokens here. The training worker still checks the limit.</p>:<>
      <p>{modelName(model)} needs its tokenizer to count tokens. This downloads only that file from Hugging Face, 2–11 MB for built-in models. Your data stays here.</p>
      <button className="secondary" disabled={!!busy} onClick={()=>act('tokenizer',async()=>{await api('tokenizer',{model});state.again()})}>{busy==='tokenizer'?'Downloading…':'Download tokenizer'}</button></>}
    {error&&<p role="alert">{error}</p>}
  </section>
}
