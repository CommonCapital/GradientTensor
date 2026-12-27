/// <reference types="vite/client" />
import {useEffect,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Buddy} from './Buddy'
import {Agent,Copy,Forty,Goals,PROMPT,Race,Reward} from './Demos'
import {Descent} from './Descent'
import {DotWord} from './DotWord'
import training from './shots/training.webp'
import results from './shots/results.webp'
import surface from './shots/surface.webp'

const GITHUB='https://github.com/CommonCapital/GradientTensor'
// Served by the studio itself, the homepage can open it.
const local=['127.0.0.1','localhost'].includes(location.hostname)
const INSTALL=`python3.12 -m venv .venv
source .venv/bin/activate
pip install "gradienttensor[rl] @ ${GITHUB}/releases/download/v0.1.0/gradienttensor-0.1.0-py3-none-any.whl" -c ${GITHUB.replace('github.com','raw.githubusercontent.com')}/v0.1.0/requirements/constraints.txt
gradienttensor serve`
const parts=[['studio','Studio'],['goals','Goals'],['rewards','Rewards'],['agents','Agents'],['speed','Speed']]
const views=[
  {name:'Plan',image:training,text:'Pick a model, bring your examples and see the memory estimate before anything starts.'},
  {name:'Results',image:results,text:'Scores before and after, the range they could really be in, and a warning when the test is too small to trust.'},
  {name:'Explore',image:surface,text:'Turn a loss surface in your hands and watch SGD, Momentum and Adam find different valleys.'}]
const models:[string,string][]=[
  ['Qwen 2.5 and 3','Fine-tuning, QLoRA and reinforcement learning. The 0.5B and 0.6B models are built in. Qwen3 0.6B learned from 300 conversations in 79 seconds, tests included.'],
  ['Llama-style','SmolLM2 is built in and needs only 367 MiB of GPU memory with QLoRA. Import others from Hugging Face or a folder.'],
  ['Mistral','H2O-Danube2 1.8B was trained on a Kaggle T4 in 106 seconds with QLoRA, then merged into a full model.'],
  ['Gemma 3','Text-only models. The 270M one took 45 seconds with LoRA on a T4.'],
  ['Nemotron','Nemotron 3 Nano 4B was trained on a Kaggle T4 in 8 minutes with QLoRA. Smaller Qwen-based ones can use every method.'],
  ['GPT-2','DistilGPT2 and public GPT-2 models. Small enough to train without a GPU: 36 seconds on a Kaggle CPU.']]

function Nav(){
  const [at,mark]=useState('')
  useEffect(()=>{
    const watch=new IntersectionObserver(all=>{for(const e of all)if(e.isIntersecting)mark(e.target.id)},{rootMargin:'-45% 0px -50%'})
    for(const e of document.querySelectorAll('#top,main section[id]'))watch.observe(e)
    return ()=>watch.disconnect()
  },[])
  return <header className="nav"><a className="brand" href="#top" aria-label="GradientTensor, back to the top"><Buddy/><b>GradientTensor</b></a>
    <nav aria-label="Sections">{parts.map(([id,name])=><a key={id} href={'#'+id} aria-current={at===id||undefined}>{name}</a>)}</nav>
    <a className="plain" href={GITHUB}>GitHub</a>{local?<a className="button" href="./">Open studio</a>:<a className="button" href="#start">Get started</a>}</header>
}
function Studio(){
  const [view,show]=useState(0)
  return <section id="studio" className="studio"><div className="lead"><h2>See every run. Trust the result.</h2><p>The studio runs in your browser, on your computer. No account.</p></div>
    <div className="tabs" role="group" aria-label="Studio views">{views.map((v,i)=><button key={v.name} type="button" aria-pressed={i===view} onClick={()=>show(i)}>{v.name}</button>)}</div>
    <div className="stage"><div className="screen">{views.map((v,i)=><img key={v.name} src={v.image} width="2040" height="1275" alt={i===view?`GradientTensor studio, ${v.name}`:''} data-on={i===view||undefined} loading="lazy"/>)}</div></div>
    <p className="studio-text" aria-live="polite">{views[view].text}</p></section>
}
function Models(){
  const [open,choose]=useState(0)
  return <section id="models" className="models"><h2>Bring a model you like</h2>
    <ul>{models.map(([name,text],i)=><li key={name} data-on={i===open||undefined}><button type="button" aria-expanded={i===open} onClick={()=>choose(i)} onPointerEnter={e=>{if(e.pointerType==='mouse')choose(i)}}>{name}</button><p>{text}</p></li>)}</ul>
    <p className="fine">Models of up to about 2.5 billion parameters can use every method, if they fit in memory. Larger ones, to about 8 billion, use QLoRA on a Kaggle T4. Qwen2.5-7B took 6 minutes and 10.2 GB there, on 300 short made-up conversations. These times are for short examples and one run each; <a href={GITHUB+'#measured-results'}>every report is on GitHub</a>.</p></section>
}
function Home(){
  return <><Nav/><main>
    <Descent><h1>Fine-tune a small model. Then prove it got better.</h1>
      <p>GradientTensor trains language models on your computer or a private Kaggle GPU, and tests them on examples they never saw.</p>
      <div className="actions"><a className="button big" href="#start">Get started</a><a className="button big quiet" href="#goals">Pick a goal</a></div>
      <p className="cue"><span aria-hidden="true"/>Scroll to train a model. Click the surface to drop a ball.</p></Descent>
    <Studio/>
    <section id="goals"><div className="lead"><h2>What should it learn?</h2><p>Choose a goal and copy the commands. No code to write.</p></div><Goals/></section>
    <section id="rewards" className="rewards"><div className="lead"><h2>No perfect answers? Score its tries.</h2><p>In reinforcement learning the model writes several answers and learns from the better ones. You decide what better means. Try being the model.</p></div><Reward/><Forty/></section>
    <section id="agents" className="light"><div className="split"><div><h2>Hand it to Claude or Codex.</h2><p>Every command prints JSON, says what went wrong and how to fix it. A built-in guide teaches agents to read results honestly, and uploads need your yes.</p>
      <div className="prompt"><p>{PROMPT}</p><Copy text={PROMPT}>Copy this prompt</Copy></div></div><Agent/></div></section>
    <section id="speed"><div className="lead"><h2>Same training. A third of the wait.</h2><p>Time spent learning in one measured job, played ten times faster.</p></div><Race/>
      <p className="fine">Qwen3-0.6B on a Kaggle Tesla T4: 300 made-up conversations of about 104 tokens, 60 updates of 8 examples, 30 of 30 test answers correct each time. The whole run, with loading and testing, went from 120 to 79 seconds. Longer examples gain less.</p></section>
    <Models/>
    <section id="start" className="start"><div className="split"><div><h2>Start with the run you just scrolled.</h2><p>It needs Python 3.12 and about 2 GB of disk space. It is tested on Macs with Apple silicon and on Linux. Then, in the studio, open Training and choose This computer.</p>
      <div className="actions"><a className="button big dark" href={GITHUB}>Get it on GitHub</a>{local&&<a className="button big clear" href="./">Open studio</a>}</div><p className="fine">Free and open source under Apache-2.0. Alpha software: interfaces can still change.</p></div>
      <div className="install"><pre tabIndex={0}>{INSTALL}</pre><Copy text={INSTALL}>Copy all</Copy></div></div></section>
  </main><footer><DotWord text="GradientTensor"/><div><span>Local first. Your examples leave this computer only when you say so.</span><nav aria-label="Footer"><a href={GITHUB}>Source</a><a href={GITHUB+'/blob/main/gradienttensor/guide.md'}>Guide</a><a href={GITHUB+'/blob/main/README.md'}>Documentation</a><a href="#top">Back to top</a></nav></div></footer></>
}
createRoot(document.getElementById('root')!).render(<Home/>)
