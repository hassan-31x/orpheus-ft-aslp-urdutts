import Link from "next/link";
import { META, REQUIRED } from "@/lib/script";
export default function Home() {
  return (
    <main>
      <h1>Urdu emotional speech: recording session</h1>
      <p>Our Urdu text-to-speech project speaks well in a neutral voice but does not yet show emotion clearly. It learns best from the <b>same sentence spoken in different emotions</b>. Your recordings fill exactly that gap.</p>
      <div className="card"><b>{REQUIRED.length} sentences, about 45 minutes</b> (do it in two sittings if you like). You need a quiet room, a laptop or phone with Chrome or Safari, and ideally earphones with a mic. Every take is uploaded and verified as you go, and you can stop and continue later.</div>
      <div className="btns"><Link href="/record"><button className="main">Start recording</button></Link><Link href="/guide"><button>Read the guide first</button></Link></div>
      <p className="small">You will need the invite code from the team lead. {META.consent}</p>
    </main>
  );
}
