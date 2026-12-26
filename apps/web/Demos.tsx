import {useEffect,useRef,useState} from 'react'
import {Buddy} from './Buddy'
import {still} from './motion'

/** True once the element has come into view. */
function useSeen<T extends Element>(){
  const ref=useRef<T>(null),[seen,see]=useState(false)
  useEffect(()=>{
    if(!ref.current)return
    const watch=new IntersectionObserver(([e])=>{if(e.isIntersecting){see(true);watch.disconnect()}},{threshold:.35})
    watch.observe(ref.current)
    return ()=>watch.disconnect()
  },[])
  return [ref,seen] as const
}

export function Copy({text,children='Copy'}:{text:string,children?:string}){
  const [done,mark]=useState('')
  const timer=useRef(0)
  useEffect(()=>()=>clearTimeout(timer.current),[])
  return <button type="button" className="copy" onClick={async()=>{
    try{await navigator.clipboard.writeText(text);mark('Copied')}catch{mark('Select the text to copy it')}
    clearTimeout(timer.current);timer.current=window.setTimeout(()=>mark(''),1800)
  }}><span aria-live="polite">{done||children}</span></button>
}

const goals=[
  {id:'sft-labels',name:'Label short texts',text:'You have texts and the right label for each. The model learns to answer with the label and nothing else.',facts:['Supervised fine-tuning','DistilGPT2','150 steps']},
  {id:'grpo-reasoning',name:'Solve problems step by step',text:'You know the final answer but not the working. The model tries, gets a score and learns from its better attempts.',facts:['Reinforcement learning','Qwen2.5-0.5B','60 updates']},
  {id:'grpo-choice',name:'Pick the right option',text:'Multiple choice with one correct letter. Wrong letters score low, and so do long explanations.',facts:['Reinforcement learning','Qwen2.5-0.5B','60 updates']},
  {id:'grpo-counting',name:'Continue a pattern',text:'Number sequences with one right next number. A small first test of reinforcement learning.',facts:['Reinforcement learning','DistilGPT2','20 updates']}]
/** Choose a goal and a place, and get the commands. */
export function Goals(){
  const [goal,choose]=useState(0)
  const [cloud,place]=useState(false)
  const g=goals[goal],lines=[`gradienttensor init ${g.id} my-run`,'gradienttensor check my-run/job.json',
    cloud?'gradienttensor train my-run/job.json --on kaggle':'gradienttensor train my-run/job.json --on local --download','gradienttensor wait RUN','gradienttensor report RUN']
  return <div className="goals">
    <div className="goal-list" role="radiogroup" aria-label="Goal">{goals.map((x,i)=><button key={x.id} type="button" role="radio" aria-checked={i===goal} tabIndex={i===goal?0:-1} onClick={()=>choose(i)} onKeyDown={e=>{
      const by=({ArrowDown:1,ArrowRight:1,ArrowUp:-1,ArrowLeft:-1} as Record<string,number>)[e.key]
      if(!by)return
      e.preventDefault();const next=(i+by+goals.length)%goals.length
      choose(next);(e.currentTarget.parentElement!.children[next] as HTMLElement).focus()
    }}><b>{x.name}</b><span className="goal-more"><span>{x.text}</span></span></button>)}</div>
    <div className="terminal">
      <div className="terminal-top"><div className="switch" role="group" aria-label="Where to train"><button type="button" aria-pressed={!cloud} onClick={()=>place(false)}>This computer</button><button type="button" aria-pressed={cloud} onClick={()=>place(true)}>Kaggle GPU</button></div><Copy text={lines.join('\n')}/></div>
      <pre key={goal+String(cloud)}>{lines.map((l,i)=><code key={l} style={{animationDelay:i*.13+'s'}}><i aria-hidden="true">$ </i>{l}</code>)}</pre>
      <div className="terminal-facts">{g.facts.map(f=><span key={f}>{f}</span>)}</div>
      <p>{cloud?'Kaggle runs are private notebooks on your own account. The command stops and asks before it uploads your examples.':'The base model is downloaded once. Your examples stay on this computer.'} Every starter comes with made-up data, so you can try it first.</p>
    </div>
  </div>
}

const NUMBER='[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\\.[0-9]+)?'
/** The rule of the answer-v1 reward in gradienttensor/rewards.py, for a reference of 35. */
function grade(text:string){
  const last=new RegExp(`^[ \\t]*(?:Answer:|####)[ \\t]*(${NUMBER})[ \\t]*$`).exec(text.trim().split('\n').pop()!)
  const formed=!!last&&(text.match(/^[ \t]*(?:Answer:|####)/gm)??[]).length===1
  const numbers=text.match(new RegExp(`(?<![\\w.,)\\]])${NUMBER}`,'g'))
  const value=formed?last![1]:numbers?.[numbers.length-1]
  return {correct:value!==undefined&&Number(value.replace(/,/g,''))===35,formed}
}
const tries=['4 × 8 = 32, then 32 + 3 = 35\nAnswer: 35','It is 35','Answer: 32','Apples are delicious.']
/** Write an answer and see what the reward would be. */
export function Reward(){
  const [text,write]=useState(tries[1])
  const [weight,weigh]=useState(.2)
  const {correct,formed}=grade(text),total=(Number(correct)+weight*Number(formed))/(1+weight)
  const bars:[string,number][]=[['Correct number',Number(correct)],['Ends with “Answer: number”',Number(formed)]]
  return <div className="reward">
    <div className="reward-ask"><p className="reward-question">Ada has 4 boxes with 8 apples in each. Ada then buys 3 apples. How many apples does Ada have now?</p>
      <label htmlFor="try">You are the model. Answer it.</label>
      <textarea id="try" rows={3} value={text} maxLength={400} onChange={e=>write(e.target.value)}/>
      <div className="reward-tries">{tries.map((t,i)=><button key={t} type="button" aria-pressed={text===t} onClick={()=>write(t)}>{['Show your work','Right, but messy','Tidy, but wrong','Nonsense'][i]}</button>)}</div>
    </div>
    <div className="reward-score">
      <div className="reward-ball" style={{'--score':total} as React.CSSProperties}><Buddy mood={total}/></div>
      <output htmlFor="try weight"><b>{total.toFixed(2)}</b> reward</output>
      {bars.map(([name,x])=><div className="bar" key={name}><span>{name}</span><i><i style={{transform:`scaleX(${x})`}}/></i><b>{x?'Yes':'No'}</b></div>)}
      <label className="weight">How much the format counts <output>{weight.toFixed(1)}</output><input id="weight" type="range" min="0" max="1" step="0.1" value={weight} onChange={e=>weigh(e.target.valueAsNumber)}/></label>
    </div>
  </div>
}

/** 40 test problems from docs/qwen3-grpo-results.json: 27 right before, 8 more after, none lost. */
export function Forty(){
  const [ref,seen]=useSeen<HTMLDivElement>()
  return <div className="forty" ref={ref} data-seen={seen||undefined}>
    <div className="forty-dots" role="img" aria-label="Of 40 test problems, 27 were right before training and 35 after.">{Array.from({length:40},(_,i)=><i key={i} data-kind={i<27?'before':i<35?'gained':undefined} style={{transitionDelay:i<27?i*.012+'s':.7+(i-27)*.12+'s'}}/>)}</div>
    <div><h3>27 right before. 35 after.</h3><p>Qwen3-0.6B on 40 word problems it never trained on, after 50 updates on a Tesla T4. Eight more were solved and none were lost. The problems are made up and share a pattern with the training set, so this does not show better arithmetic in general.</p></div>
  </div>
}

const session:[string,string][]=[
  ['you','Teach a small model to label our reviews. Tell me if it really worked.'],
  ['run','gradienttensor check my-run/job.json'],
  ['note','Ready. 100 examples, 10 kept back for the test. That is a small test, so I can only confirm a big change.'],
  ['run','gradienttensor train my-run/job.json --on local'],
  ['run','gradienttensor wait RUN'],
  ['run','gradienttensor report RUN'],
  ['done','It worked on this test: 0 of 10 right before, 10 of 10 after. The saved adapter loads and gives the same answers. I would add 200 examples before trusting it on real reviews.']]
export const PROMPT='Read AGENTS.md in https://github.com/CommonCapital/GradientTensor and install it. Then fine-tune a small model on my data. Check the job first, ask me before any upload, and tell me honestly whether the test score improved.'
/** An example of an agent working through a run. */
export function Agent(){
  const [ref,seen]=useSeen<HTMLDivElement>()
  const [shown,show]=useState(()=>still()?session.length:0)
  useEffect(()=>{
    if(!seen||shown>=session.length)return
    const timer=setTimeout(()=>show(n=>n+1),shown?session[shown-1][0]==='run'?650:1150:250)
    return ()=>clearTimeout(timer)
  },[seen,shown])
  return <div className="agent" ref={ref}>
    <ol>{session.map(([kind,text],i)=><li key={i} data-kind={kind} data-on={i<shown||undefined}>{kind==='run'?<code>{text}</code>:text}</li>)}</ol>
    <div className="agent-foot"><span>Example session</span><button type="button" disabled={shown<session.length} onClick={()=>show(0)}>Play again</button></div>
  </div>
}

const lanes=[['One by one',70],['In batches',45],['In batches, fast precision',22]] as const
/** The measured learning times, ten times faster. */
export function Race(){
  const [ref,seen]=useSeen<HTMLDivElement>()
  const [round,again]=useState(0)
  const [home,arrive]=useState<number[]>([])
  return <div className="race" ref={ref} data-go={seen||undefined}>
    {lanes.map(([name,s],i)=><div className="lane" key={name+round}>
      <div className="lane-name"><b>{name}</b><span>{s} s</span></div>
      <div className="lane-track"><div className="lane-ball" style={{animationDuration:s/10+'s'}} onAnimationEnd={e=>{if(e.target===e.currentTarget)arrive(x=>[...x,i])}}><Buddy mood={home.includes(i)?1:.7} color={['#E9B45E','#F29BC4','#9ADDFA'][i]}/></div></div>
    </div>)}
    <button type="button" className="again" onClick={()=>{arrive([]);again(round+1)}}>Race again</button>
  </div>
}
