import {useLayoutEffect,useRef} from 'react'

export function StudioNav({tabs,tab,navigate}:{tabs:string[],tab:string,navigate:(tab:string)=>void}){
  const nav=useRef<HTMLElement>(null)
  useLayoutEffect(()=>{
    const root=nav.current
    const selected=root?.querySelector<HTMLButtonElement>('button[aria-pressed="true"]')
    if(!root||!selected)return
    function position(){
      if(!root||!selected)return
      root.style.setProperty('--marker-x',(selected.offsetLeft+8)+'px')
      root.style.setProperty('--marker-y',(selected.offsetTop+selected.offsetHeight-2)+'px')
      root.style.setProperty('--marker-width',(selected.offsetWidth-16)+'px')
    }
    position()
    const observer=new ResizeObserver(position)
    observer.observe(root)
    observer.observe(selected)
    return ()=>observer.disconnect()
  },[tab])
  return <nav className="studio-nav" aria-label="Studio navigation" ref={nav}>
    {tabs.map(t=><button key={t} aria-pressed={tab===t} onClick={()=>navigate(t)}>{t}</button>)}
  </nav>
}
