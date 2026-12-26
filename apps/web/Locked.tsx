import {Buddy} from './Buddy'

export type Lock='key'|'offline'
/** Shown when the studio page cannot talk to its server. */
export function Locked({why}:{why:Lock}){
  const offline=why==='offline'
  return <main className="locked"><Buddy mood={.4}/>
    <h1>{offline?'The studio is not running':'This tab needs a new link'}</h1>
    <p>{offline?'This page is open, but the program behind it has stopped. Your saved runs are safe.':'The studio makes a new private key each time it starts, so older links stop working. It was probably restarted. Your saved runs are safe.'}</p>
    <ol>
      {offline?<li>In a terminal, open the GradientTensor folder and start it: <code>gradienttensor serve</code></li>
        :<li>Find the terminal where the studio is running. If you cannot find it, close that program and start it again with <code>gradienttensor serve</code></li>}
      <li>Open the link it prints. It looks like <code>http://127.0.0.1:8765/#…</code></li>
    </ol>
    <p>Once you open the new link in any tab of this browser, this tab continues by itself.</p>
    <div><button type="button" onClick={()=>location.reload()}>Try again</button>{!offline&&<a href="/home.html">Homepage</a>}</div></main>
}
