import {useEffect,useId,useRef,useState} from 'react'
import {still} from './motion'

/** A measured series. It draws itself in once; points added later simply appear. */
export function Line({points,label,height}:{points:[number,number][],label:string,height:number}){
  const id=useId()
  if(!points.length)return null
  const path=points.map(p=>p.join(',')).join(' '),end=points[points.length-1]
  return <svg className="line" viewBox={`0 0 400 ${height}`} role="img" aria-label={label}>
    <defs><linearGradient id={id} x1="0" y1="0" x2="0" y2="1"><stop stopColor="var(--accent)" stopOpacity=".28"/><stop offset="1" stopColor="var(--accent)" stopOpacity="0"/></linearGradient></defs>
    {points.length>1&&<polygon points={`${points[0][0]},${height} ${path} ${end[0]},${height}`} fill={`url(#${id})`}/>}
    <polyline fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinejoin="round" pathLength="1" points={path}/>
    <circle cx={end[0]} cy={end[1]} r="3.5" fill="var(--accent)" stroke="var(--well)" strokeWidth="2"/>
  </svg>
}

/** A whole number that counts to its new value. Screen readers get the final value only. */
export function Count({value}:{value:number}){
  const [shown,show]=useState(still()?value:0)
  const from=useRef(shown)
  useEffect(()=>{
    if(still()){from.current=value;show(value);return}
    const first=from.current,start=performance.now()
    let frame=requestAnimationFrame(function tick(now){
      const t=Math.min(1,Math.max(0,(now-start)/600)),next=Math.round(first+(value-first)*(1-(1-t)**3))
      from.current=next;show(next)
      if(t<1)frame=requestAnimationFrame(tick)
    })
    // Background pages get no frames, and must not keep a half-way number.
    const finish=setTimeout(()=>{from.current=value;show(value)},700)
    return ()=>{cancelAnimationFrame(frame);clearTimeout(finish)}
  },[value])
  return <><span aria-hidden="true">{shown}</span><span className="unseen">{value}</span></>
}
