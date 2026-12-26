import {flushSync} from 'react-dom'

export const still=()=>matchMedia('(prefers-reduced-motion: reduce)').matches

/** Change the page with the browser's own transition, moving in the direction of travel (1 or -1). */
export function travel(direction:number,change:()=>void){
  const root=document.documentElement
  if(!document.startViewTransition||still()){change();return}
  root.dataset.travel=direction<0?'back':'forward'  // Also ends the entrance animations of the first page.
  const move=document.startViewTransition(()=>flushSync(change))
  // A quick second click skips the first transition. That is expected, not an error.
  move.ready.catch(()=>{})
  move.finished.catch(()=>{})
}
