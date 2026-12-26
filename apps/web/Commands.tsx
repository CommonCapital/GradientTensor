import {useEffect,useLayoutEffect,useMemo,useRef,useState} from 'react'
import {Icon,icons} from './Landscape'

export type Command={group:string,name:string,note?:string,run:()=>void}
export const shortcut=/Mac|iPhone|iPad/.test(navigator.platform)?'⌘K':'Ctrl K'

/** Quick search for pages, models, datasets and actions. */
export function Commands({commands,close}:{commands:Command[],close:()=>void}){
  const dialog=useRef<HTMLDialogElement>(null),list=useRef<HTMLDivElement>(null)
  const [query,search]=useState('')
  const [chosen,choose]=useState(0)
  // Closed before it leaves the page, so focus goes back to where it was.
  useLayoutEffect(()=>{const box=dialog.current;box?.showModal();return ()=>box?.close()},[])
  const found=useMemo(()=>{
    const words=query.toLowerCase().split(/\s+/).filter(Boolean)
    return commands.filter(c=>words.every(w=>`${c.group} ${c.name} ${c.note??''}`.toLowerCase().includes(w)))
  },[commands,query])
  const at=Math.min(chosen,found.length-1)
  useEffect(()=>{list.current?.querySelector('[aria-selected=true]')?.scrollIntoView({block:'nearest'})},[at,query])
  function pick(c?:Command){if(c){close();c.run()}}
  return <dialog ref={dialog} className="commands" aria-label="Quick search" onCancel={e=>{e.preventDefault();close()}} onClick={e=>{if(e.target===dialog.current)close()}}>
    <div className="commands-box">
      <label className="commands-input"><Icon d={icons.search}/><input autoFocus type="text" role="combobox" aria-expanded="true" aria-controls="command-list" aria-autocomplete="list" aria-label="Search pages, models and actions"
        aria-activedescendant={found.length?'command-'+at:undefined} placeholder="Search pages, models and actions" value={query} onChange={e=>{search(e.target.value);choose(0)}} onKeyDown={e=>{
          if(e.nativeEvent.isComposing)return
          if(e.key==='ArrowDown')choose((at+1)%Math.max(1,found.length))
          else if(e.key==='ArrowUp')choose((at-1+found.length)%Math.max(1,found.length))
          else if(e.key==='Enter')pick(found[at])
          else return
          e.preventDefault()
        }}/><kbd>esc</kbd></label>
      <div id="command-list" role="listbox" aria-label="Results" ref={list}>
        {found.map((c,i)=><div key={c.group+c.name} className="command-row">
          {c.group!==found[i-1]?.group&&<small role="presentation">{c.group}</small>}
          <div id={'command-'+i} role="option" aria-selected={i===at} onPointerMove={()=>{if(i!==at)choose(i)}} onClick={()=>pick(c)}>{c.name}{c.note&&<span>{c.note}</span>}</div></div>)}
        {!found.length&&<p>Nothing matches “{query}”.</p>}
      </div>
    </div>
  </dialog>
}
