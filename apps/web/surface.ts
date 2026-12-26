/** A made-up loss surface in 3D, and gradient descent on it. It shows no measurements of any model. */
export type Point=[number,number]
export type Camera={yaw:number,pitch:number,zoom:number}
/** `look` is the place on the canvas the ball watches, `mood` goes from 0 (worried) to 1 (happy). */
export type Face={size:number,look?:Point,mood:number,blink?:boolean}
export type Trail={points:Point[],color:string,arrow?:boolean,face?:Face,line?:boolean}

const bump=(x:number,z:number,a:number,b:number,width:number)=>Math.exp(-((x-a)**2+(z-b)**2)/width)

/** Height at x, z in -1..1: one deep valley, one shallow valley and a hill. `shape` turns them, `time` moves small waves. */
export function height(x:number,z:number,shape:number,time=0){
  return .3*(x*x+z*z)-.66*bump(x,z,.42*Math.cos(shape),.42*Math.sin(shape),.13)
    -.36*bump(x,z,-.52*Math.cos(shape+.5),-.52*Math.sin(shape+.5),.07)
    +.4*bump(x,z,-.4*Math.sin(shape),.4*Math.cos(shape),.1)
    +.035*Math.sin(5*x+shape+time*.7)*Math.cos(4*z-time*.5)
}
export function gradient([x,z]:Point,shape:number,time=0):Point{
  const h=.001
  return [(height(x+h,z,shape,time)-height(x-h,z,shape,time))/(2*h),(height(x,z+h,shape,time)-height(x,z-h,shape,time))/(2*h)]
}

export type Method='sgd'|'momentum'|'adam'
export const methods:{id:Method,name:string,color:string}[]=[
  {id:'sgd',name:'SGD',color:'#D08A1E'},{id:'momentum',name:'Momentum',color:'#E5559B'},{id:'adam',name:'Adam',color:'#8F7BF0'}]
export const STEPS=240
export type Path={points:Point[],loss:number[],end:'lowest'|'local'|'moving'|'left'}

/** The whole path is worked out at once, so it can be played, scrubbed and recorded with the same result every time. */
export function descend(method:Method,start:Point,rate:number,shape:number,lowest:number):Path{
  let at:Point=[...start],mean:Point=[0,0],square:Point=[0,0]
  const points:Point[]=[at],loss=[height(...at,shape)]
  for(let t=1;t<=STEPS;t++){
    const g=gradient(at,shape)
    const move=(i:0|1)=>{
      if(method==='sgd')return rate*g[i]
      if(method==='momentum'){mean[i]=.9*mean[i]+g[i];return rate*mean[i]}
      mean[i]=.9*mean[i]+.1*g[i];square[i]=.999*square[i]+.001*g[i]**2
      return rate*(mean[i]/(1-.9**t))/(Math.sqrt(square[i]/(1-.999**t))+1e-8)
    }
    at=[at[0]-move(0),at[1]-move(1)]
    if(Math.abs(at[0])>1||Math.abs(at[1])>1)return {points,loss,end:'left'}
    points.push(at);loss.push(height(...at,shape))
  }
  const flat=Math.hypot(...gradient(at,shape))<.06
  return {points,loss,end:!flat?'moving':loss[loss.length-1]<lowest+.03?'lowest':'local'}
}
export function lowest(shape:number){
  let least=Infinity
  for(let i=0;i<=80;i++)for(let k=0;k<=80;k++)least=Math.min(least,height(i/40-1,k/40-1,shape))
  return least
}

/** A start near the edge from which the methods end in different valleys, if there is one. */
export function contest(shape:number,rate:number):Point{
  const least=lowest(shape)
  for(const far of [.9,.8,.7])for(let t=-far;t<=far;t+=.1)for(const at of [[t,-far],[t,far],[-far,t],[far,t]] as Point[]){
    const ends=methods.map(m=>descend(m.id,at,rate,shape,least).end)
    if(ends[0]==='local'&&ends[1]==='lowest')return at
  }
  return [.8,-.8]
}

const clamp=(x:number,low:number,high:number)=>Math.min(high,Math.max(low,x))
const TONES=48,LIGHTS=12,LOW=-.6,HIGH=.62,FLOOR=-1.02
/** Bright valleys, dark slopes: one hue from light to dark, so depth reads at a glance. */
const stops:[number,number[]][]=[[0,[146,226,255]],[.22,[56,189,248]],[.5,[27,104,148]],[.78,[27,60,84]],[1,[49,72,92]]]
const palette=Array.from({length:TONES*LIGHTS},(_,i)=>{
  const t=Math.floor(i/LIGHTS)/(TONES-1),light=.58+.62*(i%LIGHTS)/(LIGHTS-1)
  const k=Math.max(1,stops.findIndex(s=>s[0]>=t)),[a,from]=stops[k-1],[b,to]=stops[k]
  return `rgb(${from.map((c,j)=>Math.min(255,Math.round((c+(to[j]-c)*(t-a)/(b-a))*light))).join()})`
})

export class Scene{
  readonly canvas:HTMLCanvasElement
  readonly home:Camera
  private readonly cells:number
  camera:Camera
  shape=0
  time=0
  trails:Trail[]=[]
  /** Where the middle of the surface sits, as a part of the width and height. */
  middle:Point=[.5,.5]
  size=1
  /** Keep the whole surface in view: seen from above it is taller, so it is drawn smaller. */
  fit=false
  curves=false
  background=''
  private pen:CanvasRenderingContext2D
  private width=0
  private tall=0
  private levels:{shape:number,lines:[number,number,number,number][]}|undefined
  constructor(canvas:HTMLCanvasElement,home:Camera,cells:number){
    this.canvas=canvas;this.home=home;this.cells=cells
    this.camera={...home}
    this.pen=canvas.getContext('2d')!
  }
  resize(){
    const ratio=Math.min(2,devicePixelRatio||1)
    this.width=this.canvas.clientWidth;this.tall=this.canvas.clientHeight
    this.canvas.width=Math.round(this.width*ratio);this.canvas.height=Math.round(this.tall*ratio)
    this.pen.setTransform(ratio,0,0,ratio,0,0)
  }
  turn(yaw:number,pitch:number){
    this.camera.yaw+=yaw
    this.camera.pitch=clamp(this.camera.pitch+pitch,.14,1.45)
  }
  zoom(by:number){this.camera.zoom=clamp(this.camera.zoom*by,.6,2.6)}
  private place(x:number,y:number,z:number):[number,number]{
    const {yaw,pitch,zoom}=this.camera
    const across=x*Math.cos(yaw)-z*Math.sin(yaw),near=x*Math.sin(yaw)+z*Math.cos(yaw)
    const up=y*Math.cos(pitch)-near*Math.sin(pitch),size=this.fit?Math.min(this.size,this.tall/(2.75*Math.sin(pitch)+1.05*Math.cos(pitch))):this.size,s=size*zoom*4.4/(4.4-y*Math.sin(pitch)-near*Math.cos(pitch))
    return [this.width*this.middle[0]+across*s,this.tall*this.middle[1]-up*s]
  }
  private on([x,z]:Point){return this.place(x,height(x,z,this.shape,this.time)+.012,z)}
  /** Whether a slope stands between this point and the viewer. */
  private hidden([x,z]:Point){
    const {yaw,pitch}=this.camera,y=height(x,z,this.shape,this.time)+.03
    for(let t=.07;t<1.5;t+=.11){
      const a=x+t*Math.sin(yaw)*Math.cos(pitch),b=z+t*Math.cos(yaw)*Math.cos(pitch),h=y+t*Math.sin(pitch)
      if(h>.95||Math.abs(a)>1||Math.abs(b)>1)return false
      if(height(a,b,this.shape,this.time)>h)return true
    }
    return false
  }
  /** The place on the surface under a point of the canvas. */
  pick(x:number,y:number):Point|undefined{
    let best:Point|undefined,least=26
    for(let i=0;i<=60;i++)for(let k=0;k<=60;k++){
      const at:Point=[i/30-1,k/30-1],[a,b]=this.on(at),far=Math.hypot(a-x,b-y)
      if(far<least&&!this.hidden(at)){least=far;best=at}
    }
    return best&&[clamp(best[0],-.96,.96),clamp(best[1],-.96,.96)]
  }
  /** Level curves by marching squares, kept until the shape changes. */
  private contours(){
    if(this.levels?.shape===this.shape)return this.levels.lines
    const lines:[number,number,number,number][]=[],n=56
    const grid=Array.from({length:n+1},(_,i)=>Array.from({length:n+1},(_,k)=>height(2*i/n-1,2*k/n-1,this.shape)))
    for(let level=LOW;level<HIGH;level+=.09)for(let i=0;i<n;i++)for(let k=0;k<n;k++){
      const corners=[[i,k],[i+1,k],[i+1,k+1],[i,k+1]],cross:number[]=[]
      for(let c=0;c<4;c++){
        const [a,b]=corners[c],[d,e]=corners[(c+1)%4],p=grid[a][b]-level,q=grid[d][e]-level
        if(p<0!==q<0){const t=p/(p-q);cross.push(2*(a+(d-a)*t)/n-1,2*(b+(e-b)*t)/n-1)}
      }
      for(let c=0;c+3<cross.length;c+=4)lines.push([cross[c],cross[c+1],cross[c+2],cross[c+3]])
    }
    this.levels={shape:this.shape,lines}
    return lines
  }
  private line(points:[number,number][]){
    this.pen.beginPath()
    for(const p of points)this.pen.lineTo(...p)
  }
  draw(){
    const {pen,cells:n,shape,time}=this,{yaw}=this.camera
    if(!this.width)return
    pen.globalAlpha=1
    if(this.background){pen.fillStyle=this.background;pen.fillRect(0,0,this.width,this.tall)}
    else pen.clearRect(0,0,this.width,this.tall)
    pen.lineJoin=pen.lineCap='round'
    if(this.curves){
      pen.strokeStyle='#38BDF8';pen.lineWidth=1;pen.globalAlpha=.5
      pen.beginPath()
      for(const [a,b,c,d] of this.contours()){pen.moveTo(...this.place(a,FLOOR,b));pen.lineTo(...this.place(c,FLOOR,d))}
      pen.stroke()
      pen.globalAlpha=.4;pen.strokeStyle='#556473'
      this.line([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]].map(([x,z])=>this.place(x,FLOOR,z)));pen.stroke()
      for(const {points,color} of this.trails){
        pen.globalAlpha=.8;pen.strokeStyle=color;pen.lineWidth=1.6
        this.line(points.map(([x,z])=>this.place(x,FLOOR,z)));pen.stroke()
      }
    }
    // Far squares first, so near slopes cover them.
    const tall:number[][]=[],spots:[number,number][][]=[]
    for(let i=0;i<=n;i++){
      tall.push([]);spots.push([])
      for(let k=0;k<=n;k++){
        const x=2*i/n-1,z=2*k/n-1,h=height(x,z,shape,time)
        tall[i].push(h);spots[i].push(this.place(x,h,z))
      }
    }
    const right=Math.sin(yaw)>0,front=Math.cos(yaw)>0
    pen.globalAlpha=1;pen.lineWidth=.7
    for(let a=0;a<n;a++)for(let b=0;b<n;b++){
      const i=right?a:n-1-a,k=front?b:n-1-b
      const h=(tall[i][k]+tall[i+1][k+1])/2,dx=(tall[i+1][k]-tall[i][k])*n/2,dz=(tall[i][k+1]-tall[i][k])*n/2
      const light=clamp((.8-.42*dx-.3*dz)/Math.sqrt(1+dx*dx+dz*dz),0,1)
      pen.fillStyle=palette[Math.round(clamp((h-LOW)/(HIGH-LOW),0,1)*(TONES-1))*LIGHTS+Math.round(light*(LIGHTS-1))]
      pen.beginPath()
      pen.moveTo(...spots[i][k]);pen.lineTo(...spots[i+1][k]);pen.lineTo(...spots[i+1][k+1]);pen.lineTo(...spots[i][k+1]);pen.closePath()
      pen.fill()
      pen.strokeStyle=h<-.1?'rgba(214,244,255,.34)':'rgba(125,205,245,.26)'
      pen.stroke()
    }
    for(const trail of this.trails)this.run(trail)
  }
  private run({points,color,arrow,face,line=true}:Trail){
    const {pen}=this
    if(!points.length)return
    const spots=points.map(p=>this.on(p)),covered=points.map(p=>this.hidden(p))
    if(line)for(const [wide,shade] of [[5,'#0F1115'],[2.6,color]] as const){  // A dark edge keeps the path clear on bright valleys.
      pen.strokeStyle=shade;pen.lineWidth=wide
      for(let i=1;i<spots.length;i++){
        pen.globalAlpha=(covered[i]?.16:1)*(wide>3?.45:1)
        pen.beginPath();pen.moveTo(...spots[i-1]);pen.lineTo(...spots[i]);pen.stroke()
      }
    }
    const at=points[points.length-1],[x,y]=spots[spots.length-1],faint=covered[covered.length-1]?.35:1
    if(arrow){
      const g=gradient(at,this.shape,this.time),steep=Math.hypot(...g)
      if(steep>.08){
        const far=Math.min(.42,.12+steep*.16),step:Point=[-g[0]/steep*far,-g[1]/steep*far]
        const [a,b]=this.place(at[0]+step[0],height(...at,this.shape,this.time)-steep*far+.012,at[1]+step[1]),turn=Math.atan2(b-y,a-x)
        pen.globalAlpha=faint;pen.strokeStyle=pen.fillStyle='#FFFFFF';pen.lineWidth=2
        this.line([[x,y],[a,b]]);pen.stroke()
        pen.beginPath()
        for(const spin of [0,2.55,-2.55])pen.lineTo(a+8*Math.cos(turn+spin),b+8*Math.sin(turn+spin))
        pen.fill()
      }
    }
    if(face){drawBall(pen,x,y-face.size*.7,face,faint);return}
    pen.globalAlpha=.28*faint;pen.fillStyle=color;pen.beginPath();pen.arc(x,y,13,0,7);pen.fill()
    pen.globalAlpha=faint;pen.beginPath();pen.arc(x,y,6.5,0,7);pen.fill()
    pen.lineWidth=1.5;pen.strokeStyle='#0F1115';pen.stroke()
    pen.fillStyle='#FFFFFF';pen.beginPath();pen.arc(x-2,y-2,1.9,0,7);pen.fill()
  }
}

/** The ball with a face. It looks towards a point and blinks. */
function drawBall(pen:CanvasRenderingContext2D,x:number,y:number,{size:r,look,mood,blink}:Face,alpha:number){
  pen.globalAlpha=.35*alpha;pen.fillStyle='#05080B'
  pen.beginPath();pen.ellipse(x,y+r*.95,r*.8,r*.28,0,0,7);pen.fill()
  const glow=pen.createRadialGradient(x-r*.35,y-r*.45,r*.1,x,y,r)
  glow.addColorStop(0,'#FFFFFF');glow.addColorStop(.7,'#DDF3FD');glow.addColorStop(1,'#8CCDEC')
  pen.globalAlpha=Math.max(alpha,.5);pen.fillStyle=glow;pen.beginPath();pen.arc(x,y,r,0,7);pen.fill()
  const dx=look?look[0]-x:0,dy=look?look[1]-y:r,far=Math.hypot(dx,dy)||1,turn=Math.min(1,far/120)*r
  const a=x+dx/far*turn*.34,b=y+dy/far*turn*.28-r*.06
  pen.fillStyle=pen.strokeStyle='#0B1117';pen.lineWidth=r*.13
  for(const side of [-1,1]){
    pen.beginPath()
    if(blink){pen.moveTo(a+side*r*.3-r*.12,b);pen.lineTo(a+side*r*.3+r*.12,b);pen.stroke()}
    else if(mood>.9){pen.arc(a+side*r*.3,b+r*.08,r*.14,Math.PI*1.1,Math.PI*1.9);pen.stroke()}
    else{pen.ellipse(a+side*r*.3,b,r*.11,r*.19,0,0,7);pen.fill()}
  }
  pen.lineWidth=r*.09;pen.beginPath()
  if(mood>.5)pen.arc(a,b+r*.2,r*.2,Math.PI*.15,Math.PI*.85)
  else pen.arc(a,b+r*.52,r*.13,Math.PI*1.2,Math.PI*1.8)
  pen.stroke()
}

/** Turn the camera by mouse, touch or keyboard. `wheel` also allows zooming, for views that own the whole screen. */
export function steer(scene:Scene,{wheel,tap,changed}:{wheel:boolean,tap:(at:Point)=>void,changed:()=>void}){
  const {canvas}=scene,held=new Map<number,Point>(),spin:Point=[0,0]
  let moved=0,gap=0,last=0
  const where=(e:MouseEvent):Point=>{const r=canvas.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]}
  function down(e:PointerEvent){
    if(e.button)return
    canvas.setPointerCapture(e.pointerId)
    held.set(e.pointerId,where(e));spin[0]=spin[1]=0;gap=0
    if(held.size===1)moved=0
  }
  function move(e:PointerEvent){
    const before=held.get(e.pointerId)
    if(!before)return
    const now=where(e),dx=now[0]-before[0],dy=now[1]-before[1]
    held.set(e.pointerId,now);moved+=Math.hypot(dx,dy);last=e.timeStamp
    if(held.size===2){
      const [a,b]=[...held.values()],next=Math.hypot(a[0]-b[0],a[1]-b[1])
      if(gap&&wheel)scene.zoom(next/gap)
      gap=next;moved=99
    }else if(moved>4){
      canvas.dataset.held='';spin[0]=-dx*.008;spin[1]=dy*.006
      scene.turn(...spin)
    }
    changed()
  }
  function up(e:PointerEvent){
    if(!held.delete(e.pointerId))return
    delete canvas.dataset.held;gap=0
    if(e.timeStamp-last>80)spin[0]=spin[1]=0  // Held still before letting go.
    if(e.type==='pointerup'&&moved<=4){const at=scene.pick(...where(e));if(at)tap(at)}
    changed()
  }
  function roll(e:WheelEvent){e.preventDefault();scene.zoom(Math.exp(-e.deltaY*.0015));changed()}
  function reset(){scene.camera={...scene.home};spin[0]=spin[1]=0;changed()}
  function key(e:KeyboardEvent){
    const turns:Record<string,Point>={ArrowLeft:[.12,0],ArrowRight:[-.12,0],ArrowUp:[0,.08],ArrowDown:[0,-.08]}
    if(e.metaKey||e.ctrlKey||e.altKey)return
    if(turns[e.key])scene.turn(...turns[e.key])
    else if(e.key==='Home')reset()
    else if(wheel&&(e.key==='+'||e.key==='='))scene.zoom(1.1)
    else if(wheel&&e.key==='-')scene.zoom(1/1.1)
    else return
    e.preventDefault();changed()
  }
  canvas.addEventListener('pointerdown',down);canvas.addEventListener('pointermove',move)
  canvas.addEventListener('pointerup',up);canvas.addEventListener('pointercancel',up)
  canvas.addEventListener('dblclick',reset);canvas.addEventListener('keydown',key)
  if(wheel)canvas.addEventListener('wheel',roll,{passive:false})
  return {
    held:()=>held.size>0,
    reset,
    /** Let the surface run on a little after it is released. */
    glide(){
      if(held.size||Math.hypot(...spin)<.0004)return false
      scene.turn(...spin);spin[0]*=.93;spin[1]*=.88
      return true
    },
    end(){
      canvas.removeEventListener('pointerdown',down);canvas.removeEventListener('pointermove',move)
      canvas.removeEventListener('pointerup',up);canvas.removeEventListener('pointercancel',up)
      canvas.removeEventListener('dblclick',reset);canvas.removeEventListener('keydown',key)
      canvas.removeEventListener('wheel',roll)
    }
  }
}
