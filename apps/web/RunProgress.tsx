import {useEffect,useState} from 'react'
import {api,type Run} from './client'

type Observed={total?:number,submitted?:number,queued?:number,running?:number,lastQueued?:number,lastRunning?:number}
const key=(id:string)=>'gt.progress.'+id
function observations(id:string):Observed{
  try{return JSON.parse(localStorage.getItem(key(id))??'{}')}catch{return {}}
}
function remember(id:string,values:Observed){
  try{localStorage.setItem(key(id),JSON.stringify({...observations(id),...values}))}catch{/* Browser storage can be disabled. */}
}
export function rememberLaunch(id:string,total:number){remember(id,{total,submitted:Date.now()})}
export function observeCloud(id:string,status:string){
  const old=observations(id),now=Date.now()
  if(status==='queued')remember(id,{queued:old.queued??now,lastQueued:now})
  if(status==='running')remember(id,{running:old.running??now,lastRunning:now})
}
function facts(phase:string,step:number|undefined,total:number|undefined,checkpoint:number|undefined,active:boolean){
  const known=step!=null&&!!total
  return <><dl className="run-facts"><div><dt>Phase</dt><dd>{phase}</dd></div>
    <div><dt>Step</dt><dd>{step??'—'}{total!=null?' / '+total:''}</dd></div>
    <div><dt>Last checkpoint</dt><dd>{checkpoint==null?'Unreported':'Step '+checkpoint}</dd></div></dl>
    {(known||active)&&<div className="run-bar" role="progressbar" aria-label="Training steps" aria-valuemin={0} aria-valuemax={total??100} aria-valuenow={known?Math.min(step,total):undefined}
      data-active={active||undefined} data-unknown={!known||undefined}><span style={known?{transform:`scaleX(${Math.min(1,step/total)})`}:undefined}/></div>}</>
}
export function LocalProgress({run}:{run:Run}){
  const events=run.events
  const last=events.at(-1)
  const step=events.reduce((n,e)=>Math.max(n,e.step??0,e.validation_step??0,e.resumed_from??0),0)
  const checkpoint=Math.max(0,...run.checkpoints,...events.map(e=>e.checkpoint??0))
  const total=run.report?.steps??observations(run.id).total
  let phase=run.status
  if(phase==='running'){
    if(last?.validation!==undefined)phase='Finalizing'
    else if(last?.validation_step!==undefined)phase='Validation reported'
    else if(last?.checkpoint!==undefined)phase='Checkpoint saved'
    else if(step)phase='Training'
    else if(events.some(e=>e.baseline!==undefined))phase='Baseline scored'
    else phase='Starting / baseline'
  }
  return facts(phase,step,total,checkpoint||undefined,['preparing','running'].includes(run.status))
}
type Cloud={id:string,status:string,report:string|null,checkpoints:number[],planned?:number|null}
const seconds=(n:number)=>n<60?Math.round(n)+' s':Math.floor(n/60)+'m '+Math.floor(n%60)+'s'
export function CloudProgress({run}:{run:Cloud}){
  const [report,set]=useState<{steps:number,seconds:number}>()
  useEffect(()=>{
    let live=true
    set(undefined)
    if(run.report)api<{report:{steps:number,seconds:number}}>('history/'+run.report)
      .then(r=>{if(live)set(r.report)}).catch(()=>{})
    return ()=>{live=false}
  },[run.report])
  const obs=observations(run.id)
  const queued=obs.queued!=null&&obs.lastQueued!=null?seconds((obs.lastQueued-obs.queued)/1000)+' observed':'Unreported'
  const computing=report?seconds(report.seconds)+' in trainer':obs.running!=null&&obs.lastRunning!=null?
    seconds((obs.lastRunning-obs.running)/1000)+' observed in notebook':'Unreported'
  const phase:Record<string,string>={submitted:'Submitted',queued:'Queued for compute',running:'Notebook running',complete:'Completed'}
  const last=Math.max(0,...run.checkpoints)
  return <>{facts(phase[run.status]??run.status,report?.steps??(last||undefined),report?.steps??run.planned??obs.total,last||undefined,['submitted','queued','running'].includes(run.status))}
    <p className="timing">Queue · {queued}<br/>Compute · {computing}</p>
    {run.status==='running'&&<small>Notebook running includes setup. Live training steps are available in Kaggle logs.</small>}</>
}
