import {useEffect,useRef,useState} from 'react'
import {still} from './motion'
import {gradient,Scene,steer,type Point} from './surface'

const saved='gt.motion'
/** Whether decorative motion runs. The system setting wins over the choice made here. */
export function useMotion(){
  const [playing,play]=useState(()=>{try{return localStorage.getItem(saved)!=='off'}catch{return true}})
  const [reduced,reduce]=useState(still)
  useEffect(()=>{
    const query=matchMedia('(prefers-reduced-motion: reduce)')
    const listen=()=>reduce(query.matches)
    query.addEventListener('change',listen)
    return ()=>query.removeEventListener('change',listen)
  },[])
  return {moving:playing&&!reduced,reduced,toggle(){
    play(!playing)
    try{localStorage.setItem(saved,playing?'off':'on')}catch{/* Browser storage can be disabled. */}
  }}
}
export type Motion=ReturnType<typeof useMotion>

export const Icon=({d,fill}:{d:string,fill?:boolean})=><svg className="icon-mark" viewBox="0 0 16 16" aria-hidden="true" data-fill={fill||undefined}><path d={d}/></svg>
export const icons={play:'M5 3l8 5-8 5z',pause:'M5 3v10M11 3v10',expand:'M10 2h4v4M6 14H2v-4M14 2L9.5 6.5M2 14l4.5-4.5',close:'M3.5 3.5l9 9M12.5 3.5l-9 9',search:'M7 2.5a4.5 4.5 0 100 9 4.5 4.5 0 000-9M10.5 10.5L14 14',reset:'M3 8a5 5 0 101.6-3.7M3 2.5V5h2.5',camera:'M2 5h3l1-2h4l1 2h3v8H2zM8 6.8a2.2 2.2 0 100 4.4 2.2 2.2 0 000-4.4',record:'M8 4a4 4 0 100 8 4 4 0 000-8'}

/** The banner: gradient descent on a surface that can be turned. A tap drops the ball in a new place. */
export function Landscape({page,motion,explore}:{page:number,motion:Motion,explore:()=>void}){
  const canvas=useRef<HTMLCanvasElement>(null)
  const target=useRef(page)
  target.current=page
  const wake=useRef<()=>void>(()=>{})
  const {moving,reduced,toggle}=motion
  const live=useRef(moving)
  live.current=moving
  useEffect(()=>{
    const element=canvas.current
    if(!element)return
    const scene=new Scene(element,{yaw:.62,pitch:.6,zoom:1},38)
    scene.shape=page*.9;scene.fit=true
    let frame=0,last=0,seen=true,start=0,rest=0,look:Point|undefined,at:Point=[.8,-.78],speed:Point=[0,0]
    let trail:Point[]=[at]
    const sides:Point[]=[[.8,-.78],[-.84,-.7],[-.8,.82],[.84,.8]]
    function drop(from:Point){at=from;speed=[0,0];trail=[at];rest=0}
    function descend(){
      const g=gradient(at,scene.shape,scene.time)
      speed=[speed[0]*.93-g[0]*.0011,speed[1]*.93-g[1]*.0011]
      at=[Math.min(.98,Math.max(-.98,at[0]+speed[0])),Math.min(.98,Math.max(-.98,at[1]+speed[1]))]
      trail.push(at)
      if(trail.length>170)trail.shift()
      if(Math.hypot(...speed)<.0016&&trail.length>40)rest++
    }
    const hand=steer(scene,{wheel:false,changed:()=>run(),tap(from){
      drop(from)
      if(!live.current)for(let i=0;i<170;i++)descend()  // Without motion, show where it ends.
      run()
    }})
    const watch=(e:PointerEvent)=>{const r=element.getBoundingClientRect();look=[e.clientX-r.left,e.clientY-r.top]}
    addEventListener('pointermove',watch,{passive:true})
    function tick(now:number){
      frame=0
      const gliding=live.current&&hand.glide()
      if(now-last>=15){
        const step=Math.min(.05,(now-last)/1000)
        last=now
        const wanted=target.current*.9
        if(live.current){
          scene.time+=step
          scene.shape+=(wanted-scene.shape)*Math.min(1,step*3)
          if(!hand.held()&&!gliding)scene.turn(step*.07,0)
          descend()
          if(rest>150)drop(sides[++start%4])
        }else if(scene.shape!==wanted){
          scene.shape=wanted;drop(sides[start%4])
          for(let i=0;i<170;i++)descend()
        }
        scene.trails=[{points:trail,color:'#FFFFFF',face:{size:11,look,mood:rest>8?1:Math.hypot(...speed)>.012?.3:.7,blink:live.current&&now%4300<130}}]
        scene.draw()
      }
      if(live.current)run()
    }
    function run(){if(!frame&&seen&&!document.hidden)frame=requestAnimationFrame(tick)}
    wake.current=run
    if(!live.current)for(let i=0;i<170;i++)descend()
    const resized=new ResizeObserver(()=>{
      const narrow=element.clientWidth<560
      scene.middle=narrow?[.5,.47]:[.74,.47]
      scene.size=Math.min(element.clientHeight,element.clientWidth/(narrow?2.9:4.6))
      scene.resize();scene.draw();run()
    })
    const visible=new IntersectionObserver(([entry])=>{seen=entry.isIntersecting;run()})
    resized.observe(element);visible.observe(element)
    document.addEventListener('visibilitychange',run)
    return ()=>{cancelAnimationFrame(frame);frame=-1;removeEventListener('pointermove',watch);hand.end();resized.disconnect();visible.disconnect();document.removeEventListener('visibilitychange',run)}
  },[])
  useEffect(()=>wake.current(),[page,moving])
  return <>
    <canvas ref={canvas} className="landscape" tabIndex={0} role="application" aria-label="Decorative loss surface. Use the arrow keys to turn it and Home to reset the view."/>
    <div className="surface-tools">
      <span className="hint" aria-hidden="true">Drag to rotate · click to drop the ball</span>
      {!reduced&&<button type="button" className="tool" aria-label={moving?'Pause background motion':'Play background motion'} title={moving?'Pause motion':'Play motion'} onClick={toggle}><Icon d={moving?icons.pause:icons.play}/></button>}
      <button type="button" className="tool" aria-label="Explore the surface full screen" title="Explore full screen" onClick={explore}><Icon d={icons.expand}/></button>
    </div>
  </>
}
