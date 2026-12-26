import {Buddy} from './Buddy'
import {Count} from './Line'
import type {Verdict} from './Results'

type Range={correct:number,n:number,low:number,high:number}
/** Test answers before and after training, one dot for each. */
export function Outcome({before,after,improved,regressed,verdict}:{verdict:Verdict,before:Range,after:Range,improved:number[]|null,regressed:number[]|null}){
  const gained=improved?.length??0,lost=regressed?.length??0
  const says={improved:'A real improvement on this test',worse:'Clearly worse on this test',unclear:'No proven change'}[verdict.result]
  const groups:[string,string,number][]=[['kept','Right both times',after.correct-gained],['gained','Newly right',gained],['lost','No longer right',lost]]
  groups.push(['wrong','Wrong both times',after.n-groups.reduce((n,g)=>n+g[2],0)])
  const drawn=improved&&regressed&&after.n<=400&&groups.every(g=>g[2]>=0)
  return <div className="outcome">
    <div className="outcome-top"><Buddy mood={{improved:1,worse:.2,unclear:.5}[verdict.result]}/><p><b><Count value={before.correct}/> → <Count value={after.correct}/></b> of {after.n} test answers right
      <small>{says}{verdict.result==='unclear'?'. The difference could be chance.':verdict.p!=null?` (sign test, p ${verdict.p<.001?'below 0.001':'= '+verdict.p.toFixed(3)}).`:'.'}</small></p></div>
    {drawn&&<><div className="outcome-dots" aria-hidden="true">{groups.flatMap(([kind,,n])=>Array.from({length:n},(_,i)=><i key={kind+i} data-kind={kind}/>))}</div>
      <ul>{groups.filter(g=>g[2]).map(([kind,name,n])=><li key={kind}><i data-kind={kind} aria-hidden="true"/>{name} · {n}</li>)}</ul></>}
  </div>
}
