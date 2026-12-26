import {useEffect,useRef} from 'react'

const watching=new Set<SVGSVGElement>()
let pointer:[number,number]|undefined,frame=0
function look(){
  frame=0
  if(!pointer)return
  const spots=[...watching].map(e=>[e,e.getBoundingClientRect()] as const)
  for(const [e,r] of spots){
    const dx=pointer[0]-r.x-r.width/2,dy=pointer[1]-r.y-r.height/2,far=Math.hypot(dx,dy)||1,turn=Math.min(1,far/140)
    e.style.setProperty('--look-x',(dx/far*turn*5).toFixed(2)+'px')
    e.style.setProperty('--look-y',(dy/far*turn*4).toFixed(2)+'px')
  }
}
addEventListener('pointermove',e=>{pointer=[e.clientX,e.clientY];if(watching.size&&!frame)frame=requestAnimationFrame(look)},{passive:true})

/** The ball from the loss surface. Its eyes follow the pointer; `mood` goes from 0 to 1. */
export function Buddy({mood=.7,color='#DDF3FD'}:{mood?:number,color?:string}){
  const ref=useRef<SVGSVGElement>(null)
  useEffect(()=>{const e=ref.current;if(!e)return;watching.add(e);return ()=>{watching.delete(e)}},[])
  return <svg ref={ref} className="buddy" viewBox="0 0 40 40" aria-hidden="true">
    <circle cx="20" cy="20" r="18" fill={color}/><circle cx="14" cy="12" r="5" fill="#fff" opacity=".7"/>
    <g className="buddy-face">
      {mood>.9?<path d="M11 19q3.5-5 7 0M22 19q3.5-5 7 0" className="buddy-line"/>:<g className="buddy-eyes"><ellipse cx="14.5" cy="18" rx="2.2" ry="3.6"/><ellipse cx="25.5" cy="18" rx="2.2" ry="3.6"/></g>}
      <path className="buddy-line" d={mood>.6?'M15.5 25q4.5 4.500 9 0':mood>.3?'M16 27h8':'M16 28.500q4-3.500 8 0'}/>
    </g>
  </svg>
}
