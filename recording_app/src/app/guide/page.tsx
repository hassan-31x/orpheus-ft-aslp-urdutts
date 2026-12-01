import Link from "next/link";
import { META } from "@/lib/script";
export default function Guide() {
  return (
    <main>
      <h1>Recording guide</h1>
      <h3>Set up (2 minutes)</h3>
      <ul><li>Quiet room, door closed; fans, AC and TV off; phone on silent.</li><li>Mic about a hand's width (15 to 20 cm) from your mouth, same distance all session.</li><li>Wired headset or the built-in mic is fine; avoid Bluetooth earphones (they lower quality).</li></ul>
      <h3>Record</h3>
      <ol><li>Press <b>Space</b> (or tap Record), wait half a second, read the sentence in the emotion shown, stay silent half a second, press <b>Space</b> again.</li>
        <li>Not happy with it? Record again: the new take replaces the old one.</li><li>Sentences come in <b>rounds, one emotion per round</b>, so you can stay in one mood. Take a short break between rounds.</li><li>At the end the app checks that everything is stored on the server and tells you.</li></ol>
      <h3>The emotions</h3>
      <table><thead><tr><th>Emotion</th><th>How to say it</th><th>Imagine</th></tr></thead><tbody>
        {Object.entries(META.emotions).map(([k, v]) => (<tr key={k}><td style={{ background: v.color, color: "#fff", fontWeight: 700 }}>{k.toUpperCase()} {v.ur}{v.optional ? " (optional)" : ""}</td><td>{v.cue}</td><td>{v.img}</td></tr>))}
      </tbody></table>
      <p>Act it like a drama scene: clear and a little bigger than normal speech. Do <b>not</b> change, add or skip words.</p>
      <h3>Rules</h3>
      <ul><li>Read exactly what is written, including question and exclamation marks.</li><li>Same words in every emotion: only <i>how</i> you say them changes.</li><li>Pause only at a comma or full stop; keep a steady speed.</li><li>Angry means intense, not loud: if the bar turns red, move back a little.</li><li>Do not whisper unless the emotion is fearful. Do not laugh or cry through a whole sentence.</li><li>Re-record when you stumble, cough, or the app says too loud or too quiet.</li></ul>
      <div className="btns"><Link href="/record"><button className="main">Start recording</button></Link></div>
    </main>
  );
}
