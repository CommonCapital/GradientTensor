export type Turn={role:'system'|'user'|'assistant',content:string}
export type Pair={prompt:string,completion:string,history?:Turn[]}
/** Everything before the answer, readable. Models see their own chat format instead. */
export const transcript=(prompt:string,history?:Turn[])=>history?.length
  ?[...history.map(t=>`${t.role[0].toUpperCase()+t.role.slice(1)}: ${t.content}`),'User: '+prompt].join('\n'):prompt
export type Reward={template:'math-v1'|'json-v1'|'label-v1'|'choice-v1'|'answer-v1',correctness:number,format:number,group:number,tokens:number,temperature:number}
export type Spec={method:'lora'|'qlora',objective:'sft'|'grpo',reward:Reward|null,model:string,steps:number,rank:number,lr:number,seed:number,rows:Pair[],
  // Left out of saved jobs while unused, so older checkpoints still match.
  alpha?:number|null,dropout?:number,targets?:string[]|null,accumulation?:number,precision?:'standard'|'fast',batching?:boolean}
export type Job={id:string,status:string,detail:string}
export type Run=Job & {checkpoints:number[],path:string,events:{loss?:number,device?:string,step?:number,resumed_from?:number,checkpoint?:number,validation_step?:number,validation?:number,baseline?:number}[],report?:{steps?:number,before:{loss:number},after:{loss:number}}}
// The key from the link the server printed. All tabs of this browser share it, and a new link replaces it.
export const KEY='gt.key'
let opened=''
if(/^#[a-f0-9]{48}$/.test(location.hash)){
  opened=location.hash.slice(1)
  try{localStorage.setItem(KEY,opened)}catch{/* Browser storage can be disabled. */}
  history.replaceState(null,'',location.pathname+location.search)
}
export function bearer(){
  let key=opened
  try{key=localStorage.getItem(KEY)??opened}catch{/* Only this page knows the key then. */}
  return 'Bearer '+key
}
/** The server does not know this key: it was started again, or the page was opened without its link. */
export class WrongKey extends Error{}
export async function api<T>(path:string,body?:unknown,method?:'PUT'|'DELETE'|'POST'):Promise<T>{
  const res=await fetch('/api/'+path,{method:method??(body?'POST':'GET'),
    headers:{Authorization:bearer(),'Content-Type':'application/json'},
    body:JSON.stringify(body)})
  return reply(res)
}
/** Send a file as it is. */
export async function send<T>(path:string,file:File,type:string):Promise<T>{
  return reply(await fetch('/api/'+path,{method:'POST',body:file,
    headers:{Authorization:bearer(),'Content-Type':type}}))
}
async function reply(res:Response){
  if(res.status===401){
    dispatchEvent(new Event('gt.locked'))
    throw new WrongKey('The studio was restarted. Open the new link it printed.')
  }
  const data=await res.json()
  if(!res.ok)throw Error(Array.isArray(data.detail)?data.detail.map((x:any)=>x.loc.slice(1).join('.')+' · '+x.msg).join(' / '):String(data.detail))
  return data
}
export function download(spec:unknown,name="job.json"){
  save(JSON.stringify(spec,null,2),name,'application/json')
}
export function save(text:string,name:string,type='text/plain'){
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([text],{type}))
  link.download=name
  link.click()
  URL.revokeObjectURL(link.href)
}

export const QWEN='qwen2.5-0.5b'
export const QWEN3='qwen3-0.6b'
export const isQwen=(m:string)=>m===QWEN||m===QWEN3
const names:Record<string,string>={smollm2:'SmolLM2-135M',demo:'Tiny GPT-2',distilgpt2:'DistilGPT2',[QWEN]:'Qwen2.5-0.5B Instruct',[QWEN3]:'Qwen3-0.6B'}
/** Names of models imported from disk, whose IDs are hashes. */
export const nameModels=(imported:Record<string,string>)=>{Object.assign(names,imported)}
export const modelName=(m:string)=>names[m]??(m.startsWith('hf:')?m.slice(3).split('@')[0]:isImported(m)?'Imported '+m.slice(0,-56):m.slice(0,16))
// The same rules as imported(), decoder() and chat() in gradienttensor/core.py, which checks every job.
export const isImported=(m:string)=>/^(llama|qwen2|qwen3|mistral|gemma3|nemotronh)(-chat)?-[a-f0-9]{64}$/.test(m)
/** Public models at a fixed commit, other than GPT-2. */
export const isHosted=(m:string)=>/^hf:[^#]+#(llama|qwen2|qwen3|mistral|gemma3|nemotronh)(-chat)?$/.test(m)
export const isOutside=(m:string)=>isImported(m)||isHosted(m)
/** Name plus the start of the hash, because two imports can share a folder name. Other IDs stay as they are. */
export const modelRef=(m:string)=>isImported(m)?`${modelName(m)} (${m.slice(-64,-56)})`:m
export const family=(m:string)=>({qwen2:'Qwen2',qwen3:'Qwen3',mistral:'Mistral',gemma3:'Gemma 3',nemotronh:'Hybrid Nemotron'} as Record<string,string>)[m.split('#').pop()!.split('-')[0]]??'Llama-style'
export const isHybrid=(m:string)=>isOutside(m)&&family(m)==='Hybrid Nemotron'
export const isDecoder=(m:string)=>m==='smollm2'||isQwen(m)||isOutside(m)
export const isChat=(m:string)=>isQwen(m)||isImported(m)&&m.includes('-chat-')||isHosted(m)&&m.endsWith('-chat')
