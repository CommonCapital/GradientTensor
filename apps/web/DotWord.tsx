import {useEffect,useRef} from 'react'
import {still} from './motion'

/** The name in dots that move out of the way of the pointer and settle back. */
export function DotWord({text}:{text:string}){
  const canvas=useRef<HTMLCanvasElement>(null)
  useEffect(()=>{
    const element=canvas.current,pen=element?.getContext('2d')
    if(!element||!pen)return
    let dots:Float32Array=new Float32Array(),width=0,tall=0,gap=5,frame=0,seen=false,at:[number,number]|undefined
    function build(){
      if(!element||!pen)return
      const ratio=Math.min(2,devicePixelRatio||1)
      width=element.clientWidth;tall=element.clientHeight;gap=width<700?3.4:5.5
      const w=Math.ceil(width/gap),h=Math.ceil(tall/gap),small=document.createElement('canvas')
      small.width=w;small.height=h
      const ink=small.getContext('2d',{willReadFrequently:true})!
      ink.font='700 100px system-ui';ink.letterSpacing='-4px'
      const size=100*w*.98/ink.measureText(text).width
      ink.font=`700 ${size}px system-ui`;ink.letterSpacing=-size*.04+'px';ink.textAlign='center';ink.textBaseline='middle'
      ink.fillText(text,w/2,h/2)
      const data=ink.getImageData(0,0,w,h).data,found:number[]=[]
      for(let y=0;y<h;y++)for(let x=0;x<w;x++)if(data[(y*w+x)*4+3]>110)found.push(x*gap,y*gap,x*gap,y*gap,0,0)
      dots=new Float32Array(found)  // Home x and y, place x and y, speed x and y.
      element.width=width*ratio;element.height=tall*ratio;pen.setTransform(ratio,0,0,ratio,0,0)
      tick(0)
    }
    function tick(now:number){
      frame=0
      if(!pen)return
      pen.clearRect(0,0,width,tall)
      let busy=false
      const dim=new Path2D(),bright=new Path2D()
      for(let i=0;i<dots.length;i+=6){
        if(at){
          const dx=dots[i+2]-at[0],dy=dots[i+3]-at[1],far=Math.hypot(dx,dy)
          if(far<90){const push=(1-far/90)*2.6/(far||1);dots[i+4]+=dx*push;dots[i+5]+=dy*push}
        }
        dots[i+4]=(dots[i+4]+(dots[i]-dots[i+2])*.045)*.84;dots[i+5]=(dots[i+5]+(dots[i+1]-dots[i+3])*.045)*.84
        dots[i+2]+=dots[i+4];dots[i+3]+=dots[i+5]
        const moved=Math.abs(dots[i+2]-dots[i])+Math.abs(dots[i+3]-dots[i+1])
        if(moved>.2)busy=true
        const wave=Math.sin(dots[i]*.012-now*.0016+dots[i+1]*.02),r=gap*(.24+.1*wave+Math.min(.16,moved*.01))
        const path=wave>.55||moved>6?bright:dim
        path.moveTo(dots[i+2]+r,dots[i+3]);path.arc(dots[i+2],dots[i+3],r,0,7)
      }
      pen.fillStyle='#3E7391';pen.fill(dim);pen.fillStyle='#9ADDFA';pen.fill(bright)
      if(seen&&(busy||at||!still()))run()
    }
    function run(){if(!frame&&seen&&!document.hidden)frame=requestAnimationFrame(tick)}
    const move=(e:PointerEvent)=>{const r=element.getBoundingClientRect();at=[e.clientX-r.left,e.clientY-r.top];run()},leave=()=>{at=undefined;run()}
    element.addEventListener('pointermove',move);element.addEventListener('pointerleave',leave);element.addEventListener('pointercancel',leave)
    const resized=new ResizeObserver(build),visible=new IntersectionObserver(([e])=>{seen=e.isIntersecting;run()})
    resized.observe(element);visible.observe(element);document.addEventListener('visibilitychange',run)
    return ()=>{cancelAnimationFrame(frame);frame=-1;resized.disconnect();visible.disconnect();document.removeEventListener('visibilitychange',run)
      element.removeEventListener('pointermove',move);element.removeEventListener('pointerleave',leave);element.removeEventListener('pointercancel',leave)}
  },[text])
  return <canvas ref={canvas} className="dot-word" role="img" aria-label={text}/>
}
