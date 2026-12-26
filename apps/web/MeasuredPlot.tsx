import {useEffect,useState} from 'react'
import {api,modelRef} from './client'
import type {Result} from './Results'

type Entry={id:string,model:string,method:string,objective:string}
type Point={id:string,lr:number,rank:number,loss:number}
type Group={label:string,points:Point[]}

// Only reports sharing the same split, base, objective, update method and scoring budget share a plot.
function addReport(groups:Map<string,Group>,report:Result['report']){
  const lr=report.settings?.lr,rank=report.settings?.rank,loss=report.after.loss
  if(!report.split_hash||!lr||!rank||lr<=0||rank<=0||!Number.isFinite(loss))return
  const base=report.source?.revision??report.model
  const budget=report.data?.budget??(report.objective==='grpo'?undefined:12)
  if(budget===undefined)return
  const key=JSON.stringify([report.model,base,report.split_hash,report.objective??'sft',report.method??'lora',budget])
  const group=groups.get(key)??{label:modelRef(report.model)+' · '+(report.objective??'sft').toUpperCase()+' · '+(report.method??'lora')+' · '+report.split_hash.slice(0,8)+' · '+budget+' tokens',points:[]}
  group.points.push({id:report.job,lr,rank,loss});groups.set(key,group)
}
function scale(value:number,low:number,high:number){return low===high?.5:(value-low)/(high-low)}
function number(x:number){return Number(x.toPrecision(4)).toString()}

export function MeasuredPlot({entries,openRun,active}:{entries:Entry[],openRun:(id:string)=>void,active?:string}){
  const [open,toggle]=useState(false)
  const [groups,store]=useState<Group[]>([])
  const [selected,pick]=useState(0)
  const [loading,load]=useState(false)
  const [message,tell]=useState('')
  const ids=entries.map(e=>e.id).join(',')
  useEffect(()=>{
    if(!open)return
    let live=true
    async function fetchMeasurements(){
      load(true);tell('')
      const found=new Map<string,Group>()
      const keys=ids.split(',').filter(Boolean)
      let failed=0
      for(let i=0;i<keys.length&&live;i+=4){
        const batch=await Promise.allSettled(keys.slice(i,i+4).map(id=>api<Result>('history/'+id)))
        for(const item of batch){
          if(item.status==='fulfilled')addReport(found,item.value.report)
          else failed++
        }
      }
      if(live){
        store(Array.from(found.values()).filter(group=>group.points.length>=2));pick(0);load(false)
        if(failed)tell(failed+' reports could not be read.')
      }
    }
    fetchMeasurements()
    return ()=>{live=false}
  },[open,ids])
  const group=groups[selected],points=group?.points??[]
  const range=(field:'lr'|'rank'|'loss')=>[Math.min(...points.map(p=>p[field])),Math.max(...points.map(p=>p[field]))] as const
  const lr=range('lr'),rank=range('rank'),loss=range('loss')
  function position(p:Point){
    const a=scale(Math.log10(p.lr),Math.log10(lr[0]),Math.log10(lr[1]))
    const b=scale(p.rank,...rank),c=scale(p.loss,...loss)
    return {x:65+206*a+108*b,y:180-48*b-104*c}
  }
  return <details className="measured" onToggle={e=>toggle(e.currentTarget.open)}>
    <summary>Explore measured runs</summary>
    {loading?<p role="status">Reading saved validation measurements…</p>:!group?<p>Requires at least two saved runs with recorded learning rate, rank and validation loss on the same verified split, base model, objective, method and answer limit.</p>:<>
      <label>Comparable runs<select aria-label="Comparable runs" value={selected} onChange={e=>pick(Number(e.target.value))}>
        {groups.map((g,i)=><option key={i} value={i}>{g.label} · {g.points.length} runs</option>)}</select></label>
      <svg viewBox="0 0 450 215" role="group" aria-label="Measured learning rate, LoRA rank and validation loss">
        <g fill="none" stroke="var(--control-edge)"><path d="M65 76V180H271L379 132H173Z M65 180L173 132 M271 180L379 132"/></g>
        <g fill="var(--muted)" fontSize="11"><text x="8" y="55">Loss ↑</text><text x="8" y="80">{number(loss[1])}</text><text x="8" y="180">{number(loss[0])}</text><text x="64" y="195">{number(lr[0])}</text><text x="270" y="195">{number(lr[1])}</text><text x="378" y="128">{rank[1]}</text><text x="175" y="205">Learning rate → (log)</text><text x="376" y="150">Rank ↗</text></g>
        {points.map(p=>{
          const {x,y}=position(p)
          return <g key={p.id} className="run-point" role="button" tabIndex={0} aria-label={'Open run '+p.id+' at loss '+p.loss} onClick={()=>openRun(p.id)} onKeyDown={e=>{
            if(e.key==='Enter'||e.key===' '){e.preventDefault();openRun(p.id)}
          }}>
            <title>{p.id.slice(0,8)+' · lr '+p.lr+' · rank '+p.rank+' · loss '+number(p.loss)}</title>
            <circle cx={x} cy={y} r="11" fill="transparent"/>
            <circle cx={x} cy={y} r={active===p.id?6:4} fill="var(--accent)" stroke="var(--canvas)"/>
          </g>
        })}
      </svg>
      <p>{points.length} measured runs. Other training settings may vary. Select a point or its run below.</p>
      <table><thead><tr><th>Run</th><th>Rate</th><th>Rank</th><th>Val. loss</th></tr></thead><tbody>
        {points.map(p=><tr key={p.id}><td><button className="run-link" onClick={()=>openRun(p.id)}>{p.id.slice(0,7)}</button></td>
          <td>{number(p.lr)}</td><td>{p.rank}</td><td>{number(p.loss)}</td></tr>)}
      </tbody></table>
    </>}
    {message&&<p role="status">{message}</p>}
  </details>
}
