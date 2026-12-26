import {useState} from 'react'
import {download,type Spec} from './client'

type Props={job:Spec,local:boolean,compute:string,offline:boolean,cpu:boolean,owner:string,consent:boolean,valid:boolean}
export function CliCommand({job,local,compute,offline,cpu,owner,consent,valid}:Props){
  const [notice,setNotice]=useState('')
  const username=owner.trim()
  const safe=!username||/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,49}$/.test(username)
  const command=local?'gradienttensor train job.json --on local --device '+compute+(offline?'':' --download'):
    'gradienttensor train job.json --on kaggle --accelerator '+(cpu?'cpu':'gpu')+
    (username&&safe?' --owner '+username:'')+(consent?' --accept-upload':'')
  const usable=valid&&(local||safe)
  function formValid(){return (document.getElementById('config') as HTMLFormElement).reportValidity()}
  return <div className="cli-command"><h3>Run from the CLI</h3>
    <p>Save the current settings and examples, then run this command beside <code>job.json</code>.</p>
    <pre tabIndex={0}>{command}</pre>
    {!local&&!username&&<small>Without an owner, the CLI uses the last Kaggle account if available.</small>}
    {!local&&!safe&&<p role="alert">Enter a valid Kaggle username.</p>}
    {!local&&!consent&&<p>The CLI stops for upload approval. Select the upload checkbox to include its approval flag.</p>}
    <div className="row"><button className="secondary" disabled={!usable} onClick={()=>{if(formValid())download(job)}}>Save job.json</button>
    <button className="secondary" disabled={!usable} onClick={async()=>{
      if(!formValid())return
      try{await navigator.clipboard.writeText(command);setNotice('Command copied.')}
      catch{setNotice('Select the command above and copy it manually.')}
    }}>Copy CLI command</button></div>
    <small role="status">{notice}</small>
  </div>
}
