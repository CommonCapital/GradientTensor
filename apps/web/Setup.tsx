type Step={name:string,value:string,page:string,state:'ready'|'problem'|'waiting'}
const words={ready:'Ready',problem:'Needs attention',waiting:'Checking'}

/** What the next run consists of, on every page where it can be changed. */
export function SetupSteps({steps,tab,go}:{steps:Step[],tab:string,go:(page:string)=>void}){
  return <ol className="setup-steps" aria-label="Your next run">{steps.map((s,i)=><li key={s.name}>
    <button type="button" aria-current={s.page===tab?'step':undefined} data-state={s.state} onClick={()=>go(s.page)}>
      <i aria-hidden="true">{s.state==='ready'?<svg viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7"/></svg>:s.state==='problem'?'!':i+1}</i>
      <span><small>{s.name}</small><b>{s.value}</b></span><em className="unseen">{words[s.state]}</em></button></li>)}</ol>
}
