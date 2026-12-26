import {StudioNav} from './StudioNav'
import {StudioTitle,titles} from './StudioTitle'
import {SetupSteps} from './Setup'
import {Commands,shortcut,type Command} from './Commands'
import {Explore} from './Explore'
import {Icon,icons,useMotion} from './Landscape'
import {Playground} from './Playground'
import {Hub} from './Hub'
import {Import} from './Import'
import {Execution,CloudRuns} from './Execution'
import {Rewards} from './Rewards'
import {createRoot} from 'react-dom/client'
import {travel} from './motion'
import {Count} from './Line'
import {useEffect,useRef,useState} from 'react'
import {api,KEY,WrongKey,download,family,isChat,isDecoder,isImported,isHosted,modelName as label,nameModels,isQwen,QWEN,QWEN3,type Pair,type Spec} from './client'
import {Data,Preview,type Dataset,type Manifest} from './Data'
import {Checks,Alerts,overLimit,useChecks} from './Checks'
import {Lora,passes,withModel} from './Lora'
import {Runs} from './Runs'
import {Results} from './Results'
import {Buddy} from './Buddy'
import {Locked,type Lock} from './Locked'

const tabs=['Models','Datasets','RL','Training','Results','Playground']
type Setup={counting:Spec,quiz:Pair[],stories:Pair[],reasoning:string,spec:Spec,demo:Spec,models:string[],names:Record<string,string>}
const settings=[
  ['steps','Training steps',1,1000],['lr','Learning rate',0.000000000001,0.05],
  ['rank','LoRA rank',1,32],['seed','Random seed',0,2147483647]
] as const
const address=(tab:string)=>'/?page='+tab.toLowerCase()
const opened=()=>tabs.find(t=>t.toLowerCase()===new URLSearchParams(location.search).get('page'))??'Training'
function Studio(){
  const motion=useMotion()
  const [searching,search]=useState(false)
  const [exploring,explore]=useState(()=>new URLSearchParams(location.search).has('surface'))
  const [version,bump]=useState(0)
  const finished=()=>bump(x=>x+1)
  const [reward,configure]=useState<Spec["reward"]>(null)
  const [setup,init]=useState<Setup>()
  const [data,apply]=useState<Dataset>()
  const [spec,set]=useState<Spec>()
  const [manifest,preview]=useState<Manifest>()
  const [tab,go]=useState(opened)
  const [error,warn]=useState('')
  const [locked,lockOut]=useState<Lock>()
  const [busy,lock]=useState(false)
  useEffect(()=>{api<Setup>('setup').then(x=>{
    nameModels(x.names);init(x);set(x.spec);configure(x.counting.reward);apply({name:'Sentiment',rows:x.spec.rows,duplicates:0})
  }).catch(e=>{
    // fetch reports a server it cannot reach as a TypeError.
    if(e instanceof WrongKey)lockOut('key')
    else if(e instanceof TypeError)lockOut('offline')
    else warn(e.message)
  })},[])
  const ready=useRef(false)
  ready.current=!!setup
  useEffect(()=>{
    const refuse=()=>lockOut('key')
    // Another tab opened the new link.
    const unlocked=(e:StorageEvent)=>{
      if(e.key!==KEY||!e.newValue)return
      if(ready.current)lockOut(undefined)
      else location.reload()
    }
    addEventListener('gt.locked',refuse);addEventListener('storage',unlocked)
    return ()=>{removeEventListener('gt.locked',refuse);removeEventListener('storage',unlocked)}
  },[])
  useEffect(()=>{
    if(!data)return
    let current=true
    preview(undefined)
    api<Manifest>('manifest',{rows:data.rows}).then(m=>{if(current)preview(m)}).catch(e=>{if(current)warn(e.message)})
    return ()=>{current=false}
  },[data])
  const checks=useChecks(spec&&data?{...spec,rows:data.rows}:undefined)
  function navigate(next:string){
    if(next===tab){warn('');return}
    history.pushState(null,'',address(next))
    show(next)
  }
  const current=useRef(tab)
  current.current=tab
  function show(next:string){
    if(next!==current.current)travel(tabs.indexOf(next)-tabs.indexOf(current.current),()=>{go(next);warn('');window.scrollTo(0,0)})
  }
  useEffect(()=>{document.title=titles[tab]+' · GradientTensor'},[tab])
  useEffect(()=>{
    history.replaceState(null,'',address(current.current))
    const back=()=>show(opened())
    const keys=(e:KeyboardEvent)=>{
      if((e.metaKey||e.ctrlKey)&&!e.altKey&&!e.shiftKey&&e.key.toLowerCase()==='k'&&!document.querySelector('dialog.explore')){e.preventDefault();search(x=>!x)}
    }
    addEventListener('popstate',back);addEventListener('keydown',keys)
    return ()=>{removeEventListener('popstate',back);removeEventListener('keydown',keys)}
  },[])
  if(locked&&!setup)return <Locked why={locked}/>
  if(!setup||!spec||!data)return <main className={error?undefined:'connecting'}>{error||'Connecting to GradientTensor…'}</main>
  const rl=spec.objective==='grpo'
  const job={...spec,rows:data.rows,reward:rl?spec.reward:null}
  const qwen=isQwen(job.model)
  const small=job.model==='smollm2'
  const imported=isImported(job.model)
  const hosted=isHosted(job.model)
  const outside=imported||hosted
  const quantizable=isDecoder(job.model)
  const quant=job.method==='qlora'
  const compatible=(!rl||job.model==='distilgpt2'||qwen||outside)&&(!quant||(quantizable&&!rl))
  const hub=job.model.startsWith('hf:')
  const portable=hub||['demo','distilgpt2','smollm2',QWEN,QWEN3].includes(job.model)
  const samples:Dataset[]=[{name:'Sentiment',rows:setup.spec.rows,duplicates:0},{name:'Parity',rows:setup.demo.rows,duplicates:0}]
  const blocked=overLimit(checks.report)||checks.report?.tokens.status==='chat'
  const commands:Command[]=[
    ...tabs.map(t=>({group:'Go to',name:titles[t],note:t===tab?'You are here':undefined,run:()=>navigate(t)})),
    ...setup.models.map(m=>({group:'Use model',name:label(m),note:m===job.model?'Selected':undefined,run:()=>set(withModel(spec,m))})),
    ...samples.map(d=>({group:'Load sample data',name:d.name,note:d.rows.length+' examples',run:()=>apply(d)})),
    {group:'Learning method',name:'Supervised fine-tuning',run:()=>{set({...spec,objective:'sft',reward:null});navigate('Training')}},
    {group:'Learning method',name:'Reinforcement learning (GRPO)',run:()=>navigate('RL')},
    {group:'Surface',name:'Explore the loss surface',note:'Full screen',run:()=>explore(true)},
    ...(motion.reduced?[]:[{group:'Surface',name:motion.moving?'Pause background motion':'Play background motion',run:motion.toggle}])]
  return <>
    <header><a className="home-link" href="/home.html" title="Homepage"><Buddy/><b>GradientTensor</b></a><StudioNav tabs={tabs} tab={tab} navigate={navigate}/>
      <button type="button" className="search-open" aria-label="Quick search" aria-keyshortcuts="Meta+K Control+K" onClick={()=>search(true)}><Icon d={icons.search}/><span>Search</span><kbd>{shortcut}</kbd></button></header>
    {searching&&<Commands commands={commands} close={()=>search(false)}/>}
    {exploring&&<Explore motion={motion} close={()=>explore(false)}/>}
    <main><StudioTitle tab={tab} motion={motion} explore={()=>explore(true)}/>
    {!['Results','Playground'].includes(tab)&&<SetupSteps tab={tab} go={navigate} steps={[
      {name:'Model',value:label(job.model),page:'Models',state:compatible?'ready':'problem'},
      {name:'Data',value:`${data.name} · ${data.rows.length} examples`,page:'Datasets',state:blocked||checks.error?'problem':manifest&&checks.report?'ready':'waiting'},
      ...(rl&&spec.reward?[{name:'Reward',value:`${spec.reward.template} · groups of ${spec.reward.group}`,page:'RL',state:'ready' as const}]:[]),
      {name:'Training',value:`${rl?'GRPO':'Supervised'} · ${quant?'QLoRA':'LoRA'} · ${Number.isFinite(job.steps)?job.steps:'—'} steps`,page:'Training',state:!compatible||blocked||checks.error?'problem':manifest&&checks.report?'ready':'waiting'}]}/>}
    {locked&&<p role="alert">The studio was restarted, so this tab has an old key. Open the new link it printed, in another tab to keep what you entered here.</p>}
    <div className="page">{error&&<p role="alert">{error}</p>}
    <div hidden={tab!=='Models'}><article>
      <section><h2>Base models</h2>
      {setup.models.map(m=><button key={m} className="model" aria-pressed={m===spec.model} onClick={()=>set(withModel(spec,m))}>
        {label(m)}<span>{m===spec.model?'✓ Selected':'Select'}</span></button>)}
      <p>Kaggle runs support built-in models and models added from Hugging Face.</p>
      <Import done={async id=>{const next=await api<Setup>('setup');nameModels(next.names);init(next);set(withModel(spec,id))}}/>
      <Hub choose={async model=>{const next=await api<Setup>('setup');nameModels(next.names);init(next);set(withModel(spec,model));navigate('Training')}}/></section>
      <section><small>{job.model==='distilgpt2'||qwen||outside?'SFT + GRPO':'SFT'} · {quantizable?'LoRA + QLoRA':'LoRA'}</small><h2>{label(job.model)}</h2>
      {hosted?<><p>Public {family(job.model)} model · revision locked · {isChat(job.model)?'prompts use its own chat format, and conversations are supported.':'prompts are sent as plain text.'} Its weights are downloaded where it is trained. For models above about 2.5 billion parameters, use QLoRA on a Kaggle GPU.</p><pre>{job.model}</pre></>:hub?<><p>Public GPT-2 snapshot · revision locked</p><pre>{job.model}</pre></>:small?<><p>Pretrained Llama-family decoder · 135M parameters. Choose LoRA or 4-bit NF4 QLoRA for supervised training.</p><pre>HuggingFaceTB/SmolLM2-135M @ 93efa2f097d5</pre></>:job.model===QWEN3?<><p>Instruction-tuned chat model · 596M parameters · Apache-2.0. Prompts are sent as a user message in Qwen's chat format, and conversations are supported. Its thinking mode is always turned off. The download is about 1.5 GB; use Kaggle GPU on computers with limited memory.</p><pre>Qwen/Qwen3-0.6B @ c1899de289a0</pre></>:qwen?<><p>Instruction-tuned chat model · 494M parameters · Apache-2.0. Prompts are sent as a user message in Qwen's chat format, and conversations with several turns are supported. The download is about 1 GB; use Kaggle GPU on computers with limited memory.</p><pre>Qwen/Qwen2.5-0.5B-Instruct @ 7ae557604adf</pre></>:job.model==='distilgpt2'?<><p>Pretrained GPT-2 decoder. The worker downloads the frozen base from Hugging Face.</p><pre>distilbert/distilgpt2 @ 2290a62682d0</pre></>:imported?<><p>Imported {family(job.model)} model · {isChat(job.model)?`prompts use its own chat format, and conversations are supported.${job.model.startsWith('qwen3')?' Thinking is always turned off.':''}`:'prompts are sent as plain text. It has no chat format that whole conversations can be trained on.'}</p><p>Runs on this computer. For Kaggle, attach the model folder in the standalone notebook.</p><pre>{job.model}</pre></>:job.model==='demo'?<p>Randomly initialized two-layer model for pipeline checks.</p>:<pre>{job.model}</pre>}
      <p>Maximum sequence · {job.model==='demo'?'128':portable&&!hub?'512':'up to 512'} tokens including {isChat(job.model)?'the chat format, ':''}the answer and EOS</p>
      <button onClick={()=>navigate('Datasets')}>Prepare dataset →</button></section>
    </article></div>
    <div hidden={tab!=='Datasets'}><article>
      <Data apply={apply} samples={samples}/>
      <div className="right">{manifest&&<Preview data={data} manifest={manifest}/>}
      <Checks data={data} model={job.model} state={checks} apply={apply}/>
      <button disabled={!manifest} onClick={()=>navigate('Training')}>Configure training →</button></div>
    </article></div>
    {reward&&tab==='RL'&&<Rewards config={reward} change={configure} rows={data.rows} reasoning={setup.reasoning}
      examples={{'label-v1':{name:'Sentiment',rows:setup.spec.rows},'choice-v1':{name:'Multiple choice',rows:setup.quiz},'answer-v1':{name:'Word problem',rows:setup.stories}}}
      load={d=>apply(d.name?{...d,duplicates:0}:{...data,rows:d.rows})}
      start={()=>{/* Qwen writes one digit per token */const c=qwen&&setup.counting.reward?{...setup.counting,model:job.model,reward:{...setup.counting.reward,tokens:8}}:setup.counting;set(c);configure(c.reward);apply({name:'Counting',rows:c.rows,duplicates:0});navigate('Training')}}
      use={async()=>{
        const next:Spec={...withModel(job,qwen||outside?job.model:'distilgpt2'),objective:'grpo',method:'lora',batching:false,reward}
        try{
          await api('memory',next)
          set(next);navigate('Training')
        }catch(e){warn(String(e))}
      }}/>}
    <div hidden={tab!=='Training'}><article>
      <section><h2>Experiment</h2>
      <label>Objective<select aria-label="Objective" value={spec.objective} onChange={e=>{
        if(e.target.value==='grpo')navigate('RL')
        else set({...spec,objective:'sft',reward:null})
      }}><option value="sft">Supervised fine-tuning</option><option value="grpo">GRPO</option></select></label>
      <label>Parameter update<select aria-label="Parameter update" value={job.method} onChange={e=>set({...spec,method:e.target.value==='qlora'?'qlora':'lora',precision:e.target.value==='qlora'?'standard':spec.precision})}>
        <option value="lora">LoRA · full-precision base</option>
        <option value="qlora" disabled={!quantizable||rl}>QLoRA · 4-bit NF4</option>
      </select></label>
      {quant&&<p>Requires a CUDA GPU and supervised training. The notebook uses double quantization and FP16 compute.</p>}
      {rl&&spec.reward&&<button className="model" onClick={()=>navigate('RL')}>{spec.reward.template} · group {spec.reward.group} · {spec.reward.tokens} tokens <span>Edit ↗</span></button>}
      {quant&&!quantizable&&<p role="alert">Select SmolLM2, Qwen or an imported model other than GPT-2, or change the update method to LoRA.</p>}
      {rl&&!compatible&&<p role="alert">GRPO requires DistilGPT2, Qwen or an imported model other than GPT-2. Change the base model or select supervised fine-tuning.</p>}
      <form id="config" onSubmit={async e=>{
        e.preventDefault();lock(true);warn('')
        try{download(await api('notebook',job),'GradientTensor.ipynb')}catch(err){warn(String(err))}finally{lock(false)}
      }}><div className="grid">{settings.map(([key,title,min,max])=><label key={key}>{title}
        <input required type="number" min={min} max={max} step={key==='lr'?'any':1} value={Number.isNaN(job[key])?'':job[key]} onChange={e=>set({...spec,[key]:e.target.valueAsNumber})}/></label>)}</div>
      <Lora spec={spec} set={set}/></form>
      </section>
      <div className="right"><section><small>RUN PLAN</small><h2>Training destination</h2>
      {manifest&&<div className="stats">{['train','validation','test'].map(k=><div key={k}><strong><Count value={manifest.counts[k]}/></strong>{k}</div>)}</div>}
      <p>{(job.accumulation??1)>1?`${job.accumulation} ${rl?'prompt groups':'examples'} per update`:rl?'One prompt group per update':'One example per update'} · {manifest&&Number.isFinite(passes(job,manifest.counts.train))?passes(job,manifest.counts.train).toFixed(2):'—'} passes over training data</p>
      <Alerts report={checks.report}/>
      <Execution job={job} portable={portable} valid={compatible&&!!manifest&&!overLimit(checks.report)&&checks.report?.tokens.status!=='chat'} busy={busy} started={()=>navigate('Results')}/>
      <button className="secondary" onClick={()=>navigate('Results')}>Review results →</button></section></div>
    </article></div>
    <div hidden={tab!=='Results'}><article>{tab==='Results'&&<><Results key={version}/><div className="right"><CloudRuns finished={finished}/><Runs finished={finished}/></div></>}</article></div>
    {tab==='Playground'&&<Playground/>}</div>
    </main></>
}
createRoot(document.getElementById('root')!).render(<Studio/>)
