import {Landscape,type Motion} from './Landscape'

export const titles:Record<string,string>={Training:'Training dashboard',Models:'Model studio',Datasets:'Dataset studio',RL:'RL studio',Results:'Run results',Playground:'Model playground'}
const purpose:Record<string,string>={
  Models:'Choose the model you want to teach.',Datasets:'Bring examples of the answers you want.',RL:'Score answers, and let the model learn from the scores.',
  Training:'Check the plan, then start the run.',Results:'See whether training really helped.',Playground:'Ask the base and the trained model the same question.'}

export function StudioTitle({tab,motion,explore}:{tab:string,motion:Motion,explore:()=>void}){
  return <div className="studio-title">
    <Landscape page={Object.keys(titles).indexOf(tab)} motion={motion} explore={explore}/>
    <div className="title-copy" key={tab}><h1>{titles[tab]}</h1><p>{purpose[tab]}</p></div>
  </div>
}
