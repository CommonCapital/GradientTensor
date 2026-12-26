import {useEffect,useRef,useState,type ReactNode} from 'react'
import {contest,descend,gradient,height,lowest,Scene,steer,type Point,type Trail} from './surface'
import {still} from './motion'
import {LOSS} from './run'

const clamp=(x:number)=>Math.min(1,Math.max(0,x)),smooth=(x:number)=>{const t=clamp(x);return t*t*(3-2*t)}
const LAST=LOSS.length
/** The recorded losses jump from example to example. The ball follows their running average. */
const AVERAGE=LOSS.reduce<number[]>((all,x)=>[...all,all.length?all[all.length-1]*.8+x*.2:x],[])
const SHAPE=0,START=contest(SHAPE,.04)
/** The first view has the ball at the back, high above the valleys. */
const YAW=Math.atan2(-START[0],-START[1])-.55
/** One downhill path, and the place on it that is as low as the loss at each step. */
const track=(()=>{
  const {points,loss}=descend('momentum',START,.012,SHAPE,lowest(SHAPE)),end=loss.indexOf(Math.min(...loss))
  const top=loss[0],low=loss[end]
  return (step:number):Point=>{
    const i=Math.min(LAST-1,Math.floor(step)),next=Math.min(LAST-1,i+1),value=AVERAGE[i]+(AVERAGE[next]-AVERAGE[i])*(step-i)
    const wanted=low+(top-low)*clamp(value/AVERAGE[0])
    let k=0
    while(k<end&&loss[k]>wanted)k++
    if(!k)return points[0]
    const part=clamp((loss[k-1]-wanted)/(loss[k-1]-loss[k]||1)),a=points[k-1],b=points[k]
    return [a[0]+(b[0]-a[0])*part,a[1]+(b[1]-a[1])*part]
  }
})()
const chart=LOSS.map((x,i)=>`${(i/(LAST-1)*300).toFixed(1)},${(64-x/8.3*60).toFixed(1)}`).join(' ')

/** The first screens: scrolling is the training run. */
export function Descent({children}:{children:ReactNode}){
  const box=useRef<HTMLDivElement>(null),canvas=useRef<HTMLCanvasElement>(null)
  const [step,count]=useState(0)
  const [beat,tell]=useState(0)
  useEffect(()=>{
    const element=canvas.current,outer=box.current
    if(!element||!outer)return
    const quiet=still()
    const scene=new Scene(element,{yaw:YAW,pitch:.6,zoom:1},46)
    scene.shape=SHAPE;scene.curves=true
    type Loose={at:Point,speed:Point,trail:Point[],age:number,size:number}
    let loose:Loose[]=[],frame=0,last=0,seen=true,narrow=false,look:Point|undefined,base=[0,0,1],shownStep=-1,shownBeat=-1,cheer=0
    const hand=steer(scene,{wheel:false,changed:()=>run(),tap(at){
      loose=[...loose.slice(-11),{at,speed:[0,0],trail:[],age:0,size:7+Math.random()*5}];cheer=1;run()
    }})
    const listen=(e:PointerEvent)=>{const r=element.getBoundingClientRect();look=[e.clientX-r.left,e.clientY-r.top]}
    addEventListener('pointermove',listen,{passive:true})
    function tick(now:number){
      frame=0
      const pass=last?Math.min(.05,(now-last)/1000):0
      last=now
      const r=outer!.getBoundingClientRect(),p=clamp(-r.top/Math.max(1,r.height-innerHeight))
      const training=clamp((p-.3)/.46),at=training**1.7*(LAST-1),whole=Math.round(at)
      const next=p<.14?0:p<.4?1:p<.77?2:3
      if(whole!==shownStep){shownStep=whole;count(whole)}
      if(next!==shownBeat){shownBeat=next;tell(next)}
      // The camera follows the scroll, and keeps whatever turn the visitor added.
      const enter=smooth(p/.24),dive=smooth((p-.3)/.25)-smooth((p-.72)/.22)
      const wanted=[quiet?0:p*2.5,.2*enter+.08*dive,1-.14*enter+.14*dive]
      scene.turn(wanted[0]-base[0],wanted[1]-base[1]);scene.camera.zoom*=wanted[2]/base[2];base=wanted
      const gliding=hand.glide()
      if(!quiet&&!hand.held()&&!gliding)scene.turn(pass*.045*(1-enter),0)
      scene.middle=narrow?[.5,.36+.02*enter]:[.72,.5+.015*enter]
      const trail:Point[]=[]
      for(let k=0;k<=70;k++)trail.push(track(at*k/70))
      for(const b of loose){
        const g=gradient(b.at,SHAPE)
        b.speed=[b.speed[0]*.95-g[0]*.00085,b.speed[1]*.95-g[1]*.00085]
        b.at=[Math.min(.98,Math.max(-.98,b.at[0]+b.speed[0])),Math.min(.98,Math.max(-.98,b.at[1]+b.speed[1]))]
        b.trail.push(b.at);if(b.trail.length>46)b.trail.shift()
        b.age+=pass
      }
      loose=loose.filter(b=>b.age<14);cheer=Math.max(0,cheer-pass*.7)
      const blink=!quiet&&now%4200<130
      const balls:Trail[]=[{points:trail,color:'#FFFFFF',face:{size:narrow?13:19,look,mood:Math.max(cheer,p<.3?.6:training<1?.4:1),blink}},
        ...loose.map(b=>({points:b.trail,color:'#9ADDFA',face:{size:narrow?b.size*.8:b.size,look,mood:Math.hypot(...b.speed)<.002?1:.3,blink}}))]
      const up=(q:Point)=>q[0]*Math.sin(scene.camera.yaw)+q[1]*Math.cos(scene.camera.yaw)
      scene.trails=balls.sort((a,b)=>up(a.points[a.points.length-1])-up(b.points[b.points.length-1]))
      scene.draw()
      if(!quiet||loose.length)run()
    }
    function run(){if(!frame&&seen&&!document.hidden)frame=requestAnimationFrame(tick)}
    const resized=new ResizeObserver(()=>{
      const w=element.clientWidth,h=element.clientHeight
      narrow=w<820;scene.size=narrow?Math.min(w/2.9,h/4):Math.min(h/2.85,w/4.7);scene.resize();run()
    })
    const visible=new IntersectionObserver(([entry])=>{seen=entry.isIntersecting;last=0;run()})
    resized.observe(element);visible.observe(outer)
    addEventListener('scroll',run,{passive:true});document.addEventListener('visibilitychange',run)
    return ()=>{cancelAnimationFrame(frame);frame=-1;hand.end();resized.disconnect();visible.disconnect()
      removeEventListener('pointermove',listen);removeEventListener('scroll',run);document.removeEventListener('visibilitychange',run)}
  },[])
  const trained=beat===3
  return <div className="descent" ref={box} id="top"><div className="descent-view" data-beat={beat}>
    <canvas ref={canvas} tabIndex={0} role="application" aria-label="Loss surface with a ball. Arrow keys turn it, Home resets the view."/>
    <div className="beat hero" data-on={beat===0||undefined} inert={beat!==0}>{children}</div>
    <div className="story" data-on={beat>0||undefined} inert={beat===0}>
      <div className="beats">
        <div className="beat" data-on={beat===1||undefined} inert={beat!==1}><h2>Before training, it rambles.</h2><p>We ask DistilGPT2 to label a review. It repeats itself instead.</p></div>
        <div className="beat" data-on={beat===2||undefined} inert={beat!==2}><h2>Then 150 small steps downhill.</h2><p>Each step shows one example and nudges a small adapter. The ball follows the recorded loss.</p></div>
        <div className="beat" data-on={trained||undefined} inert={!trained}><h2>Same question. One clear answer.</h2><p>On 10 reviews it never trained on, it went from 0 right to 10. <a href="#start">Run it yourself</a></p></div>
      </div>
      <div className="ask" data-trained={trained||undefined}>
        <p>Review: The book was dreadful.<br/>Sentiment:</p>
        <div className="ask-answers"><p className="ask-before">I was very disappointed. I was very disappointed. I was</p><p className="ask-after" aria-hidden={!trained}>negative</p></div>
      </div>
      <div className="meter"><div><span>Step <b>{step+1}</b> of 150</span><span>Loss <b>{LOSS[step].toFixed(2)}</b></span></div>
        <svg viewBox="0 0 300 68" preserveAspectRatio="none" aria-hidden="true"><polyline points={chart} className="meter-all"/><polyline points={chart} className="meter-done" style={{clipPath:`inset(-4px ${100-step/(LAST-1)*100}% -4px 0)`}}/></svg>
        <small>Recorded on a Tesla T4: 11.8 seconds in the trainer, made-up reviews. The surface is an illustration.</small></div>
    </div>
  </div></div>
}
