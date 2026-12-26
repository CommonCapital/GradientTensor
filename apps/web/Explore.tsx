import {useEffect,useLayoutEffect,useMemo,useRef,useState} from 'react'
import {contest,descend,lowest,methods,Scene,steer,STEPS,type Method,type Point} from './surface'
import {Icon,icons,type Motion} from './Landscape'
import {still} from './motion'

const RATE=.04
const LOOP=8  // Seconds in a recorded turn.
const ends={lowest:'Lowest valley',local:'Stuck in a side valley',moving:'Still moving',left:'Left the surface'}

function store(blob:Blob,name:string){
  const link=document.createElement('a')
  link.href=URL.createObjectURL(blob);link.download=name;link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}

/** Full-screen surface: choose a start, compare optimizers, turn it, and save a picture or a looping video. */
export function Explore({motion,close}:{motion:Motion,close:()=>void}){
  const dialog=useRef<HTMLDialogElement>(null),canvas=useRef<HTMLCanvasElement>(null)
  const scene=useRef<Scene>(null),hand=useRef<ReturnType<typeof steer>>(null),redraw=useRef<()=>void>(()=>{})
  const [start,from]=useState<Point>(()=>contest(0,RATE))
  const [rate,learn]=useState(RATE)
  const [shape,reshape]=useState(0)
  const [shown,show]=useState<Method[]>(['sgd','momentum','adam'])
  const [curves,level]=useState(true)
  const [arrows,point]=useState(true)
  const [orbit,circle]=useState(motion.moving)
  const [playing,play]=useState(()=>!still())
  const [step,seek]=useState(()=>still()?STEPS:0)
  const [clean,hide]=useState(false)
  const [recording,record]=useState(false)
  const [message,tell]=useState('')
  const least=useMemo(()=>lowest(shape),[shape])
  const paths=useMemo(()=>methods.map(m=>({...m,...descend(m.id,start,rate,shape,least)})),[start,rate,shape,least])
  // The drawing loop reads the latest settings without starting again.
  const now=useRef({paths,shown,curves,arrows,orbit,playing,shape,recording})
  Object.assign(now.current,{paths,shown,curves,arrows,orbit,playing,shape,recording})
  const head=useRef(step)
  function restart(){head.current=0;seek(0);play(true)}
  // Closed before it leaves the page, so focus goes back to where it was.
  useLayoutEffect(()=>{
    const element=canvas.current,box=dialog.current
    if(!element||!box)return
    box.showModal()
    const view=scene.current=new Scene(element,{yaw:2.75,pitch:.86,zoom:1},58)
    view.background='#0B0E12'
    hand.current=steer(view,{wheel:true,changed:()=>run(),tap:at=>{from(at);head.current=0;seek(0);play(true)}})
    let frame=0,last=0,shownStep=-1
    function tick(time:number){
      const set=now.current,pass=last?Math.min(.05,(time-last)/1000):0
      frame=0;last=time
      const gliding=hand.current!.glide()
      if(set.orbit&&!set.recording&&!hand.current!.held())view.turn(pass*.16,0)
      if(set.playing&&!set.recording){
        head.current=Math.min(STEPS,head.current+pass*34)
        if(head.current>=STEPS)play(false)
      }
      const whole=Math.floor(head.current)
      if(whole!==shownStep){shownStep=whole;seek(whole)}
      paint()
      if(gliding||set.orbit||set.playing||set.recording)run()
      else last=0
    }
    function paint(){
      const set=now.current,part=head.current%1,whole=Math.floor(head.current)
      view.shape=set.shape;view.curves=set.curves
      view.trails=set.paths.filter(p=>set.shown.includes(p.id)).map(p=>{
        const points=p.points.slice(0,whole+1),next=p.points[whole+1],end=points[points.length-1]
        if(next)points.push([end[0]+(next[0]-end[0])*part,end[1]+(next[1]-end[1])*part])
        return {points,color:p.color,arrow:set.arrows}
      })
      view.draw()
    }
    function run(){if(!frame)frame=requestAnimationFrame(tick)}
    redraw.current=run
    const resized=new ResizeObserver(()=>{
      const w=element.clientWidth,h=element.clientHeight
      const narrow=w<760
      view.middle=[.5,narrow?.46:.4];view.size=Math.min(h/3.6,w/(narrow?3:3.6));view.resize();paint()
    })
    resized.observe(element);run()
    return ()=>{cancelAnimationFrame(frame);frame=-1;hand.current?.end();resized.disconnect();box.close()}
  },[])
  useEffect(()=>redraw.current(),[paths,shown,curves,arrows,orbit,playing,recording,step])
  const running=useRef<MediaRecorder>(null)
  useEffect(()=>()=>{if(running.current?.state==='recording'){running.current.ondataavailable=null;running.current.onstop=null;running.current.stop()}},[])
  async function film(){
    const element=canvas.current,view=scene.current
    const type=['video/mp4;codecs=avc1.640033','video/mp4','video/webm;codecs=vp9','video/webm'].find(t=>window.MediaRecorder?.isTypeSupported(t))
    if(!element||!view||!type||!element.captureStream){tell('This browser cannot record video. Save a picture instead.');return}
    const stream=element.captureStream(60),parts:Blob[]=[]
    const recorder=running.current=new MediaRecorder(stream,{mimeType:type,videoBitsPerSecond:16e6})
    recorder.ondataavailable=e=>{if(e.data.size)parts.push(e.data)}
    recorder.onstop=()=>{
      stream.getTracks().forEach(t=>t.stop())
      store(new Blob(parts,{type:type.split(';')[0]}),'gradient-descent.'+(type.includes('mp4')?'mp4':'webm'))
      record(false);tell('Video saved.')
    }
    play(false);record(true);tell('Recording one full turn, '+LOOP+' seconds…')
    now.current.recording=true
    const yaw=view.camera.yaw,begin=performance.now()
    head.current=0
    recorder.start()
    requestAnimationFrame(function turn(time){
      if(recorder.state!=='recording')return
      const t=Math.min(1,Math.max(0,(time-begin)/1000/LOOP))
      view.camera.yaw=yaw+2*Math.PI*t  // Ends where it began, so the clip loops.
      head.current=Math.min(STEPS,t*1.25*STEPS)
      if(t<1)requestAnimationFrame(turn)
      else recorder.stop()
    })
  }
  const flip=(id:Method)=>show(shown.includes(id)?shown.filter(x=>x!==id):[...shown,id])
  return <dialog ref={dialog} className="explore" data-clean={clean||undefined} aria-label="Loss surface explorer" onCancel={e=>{
      e.preventDefault()
      if(clean)hide(false)
      else close()
    }} onKeyDown={e=>{
      if((e.target as HTMLElement).matches('input'))return
      if(e.key==='h'&&!e.metaKey&&!e.ctrlKey){hide(!clean);e.preventDefault()}
    }}>
    <canvas ref={canvas} tabIndex={0} role="application" aria-label="Loss surface. Arrow keys turn it, plus and minus zoom, Home resets the view."/>
    <div className="explore-head"><div><h2>Loss surface</h2><p>Click anywhere to choose the starting point. Drag to rotate, scroll or pinch to zoom.</p></div>
      <button type="button" className="tool" aria-label="Close" title="Close" onClick={close}><Icon d={icons.close}/></button></div>
    <div className="explore-race" role="group" aria-label="Optimizers">
      {paths.map(p=>{
        const i=Math.min(step,p.points.length-1),done=step>=p.points.length-1||step>=STEPS
        return <button key={p.id} type="button" aria-pressed={shown.includes(p.id)} onClick={()=>flip(p.id)}>
          <i style={{background:p.color}}/><b>{p.name}</b><output>{p.loss[i].toFixed(3)}</output><span>{done?ends[p.end]:'Descending'}</span></button>
      })}
      <p>Height is the loss. This is an example function, not your model.</p>
    </div>
    <div className="explore-bar">
      <div className="play-line"><button type="button" className="tool" aria-label={playing?'Pause':step>=STEPS?'Replay':'Play'} disabled={recording} onClick={()=>step>=STEPS&&!playing?restart():play(!playing)}><Icon d={playing?icons.pause:icons.play}/></button>
        <input type="range" aria-label="Step" min="0" max={STEPS} value={step} disabled={recording} onChange={e=>{play(false);head.current=e.target.valueAsNumber;seek(head.current)}}/>
        <output>Step {step}</output></div>
      <label className="rate">Learning rate <output>{rate.toFixed(3)}</output><input type="range" aria-label="Learning rate" min="-2.5" max="-0.5" step="0.02" value={Math.log10(rate)} disabled={recording}
        onChange={e=>{learn(10**e.target.valueAsNumber);restart()}}/></label>
      <div className="explore-options">
        <button type="button" className="chip" aria-pressed={curves} onClick={()=>level(!curves)}>Level curves</button>
        <button type="button" className="chip" aria-pressed={arrows} onClick={()=>point(!arrows)}>Downhill arrow</button>
        <button type="button" className="chip" aria-pressed={orbit} onClick={()=>circle(!orbit)}>Auto-rotate</button>
        <button type="button" className="chip" disabled={recording} onClick={()=>{const next=(shape+.9)%6.3;reshape(next);from(contest(next,rate));restart()}}>New surface</button>
        <button type="button" className="chip" onClick={()=>hand.current?.reset()}><Icon d={icons.reset}/>Reset view</button>
        <button type="button" className="chip" title="Press H" onClick={()=>hide(true)}>Hide controls</button>
        <button type="button" className="chip" disabled={recording} onClick={()=>canvas.current?.toBlob(b=>{if(b){store(b,'gradient-descent.png');tell('Picture saved.')}})}><Icon d={icons.camera}/>Save picture</button>
        <button type="button" className="chip" disabled={recording} onClick={film}><Icon d={icons.record}/>{recording?'Recording…':'Record video'}</button>
      </div>
      <p role="status">{message}</p>
    </div>
    {clean&&<button type="button" className="explore-back" onClick={()=>hide(false)}>Show controls</button>}
  </dialog>
}
