"use client";

import { useCallback, useEffect, useState } from "react";
import { API_URL, api, Artifact, downloadUrl, Job, Voice } from "../lib/api";

type Tab = "overview" | "voices" | "studio" | "story" | "avatar";
type Line = { kind: "dialogue" | "narration" | "pause"; voice_id: string; text: string; pause_ms: number; emotion: string };

const emptyLine = (): Line => ({ kind: "dialogue", voice_id: "", text: "", pause_ms: 0, emotion: "" });

export default function Home() {
  const [tab, setTab] = useState<Tab>("overview");
  const [token, setToken] = useState("");
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);
  const [voices, setVoices] = useState<Voice[]>([]);
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState("");
  const [referenceText, setReferenceText] = useState("");
  const [voiceFile, setVoiceFile] = useState<File | null>(null);
  const [consent, setConsent] = useState(false);
  const [selectedVoice, setSelectedVoice] = useState("");
  const [speechText, setSpeechText] = useState("");
  const [speed, setSpeed] = useState(1);
  const [storyTitle, setStoryTitle] = useState("A small brave idea");
  const [lines, setLines] = useState<Line[]>([emptyLine(), emptyLine()]);
  const [videoAudioId, setVideoAudioId] = useState("");
  const [avatarFile, setAvatarFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState("");

  const refresh = useCallback(async (key = token) => {
    try {
      const [v, a] = await Promise.all([
        api<Voice[]>("/api/voices", key), api<Artifact[]>("/api/artifacts", key),
      ]);
      setVoices(v); setArtifacts(a);
      if (!selectedVoice && v[0]) setSelectedVoice(v[0].id);
    } catch (e) { setError(e instanceof Error ? e.message : "Could not load studio data"); return false; }
    return true;
  }, [token, selectedVoice]);

  useEffect(() => {
    const saved = sessionStorage.getItem("voice-studio-token") ?? "";
    setToken(saved);
    fetch(`${API_URL}/api/health`, { cache: "no-store" })
      .then(r => r.json()).then(setHealth).catch(() => setHealth({ status: "offline" }));
  }, []);

  useEffect(() => { if (token) void refresh(token); }, [token, refresh]);

  useEffect(() => {
    if (!job || !["queued", "running"].includes(job.status)) return;
    const timer = window.setInterval(async () => {
      try {
        const next = await api<Job>(`/api/jobs/${job.id}`, token);
        setJob(next);
        if (next.status === "completed") { setNotice("Render completed."); await refresh(); }
      } catch (e) { setError(e instanceof Error ? e.message : "Job polling failed"); }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [job, token, refresh]);


  async function withBusy(action: () => Promise<void>) {
    setError(""); setNotice(""); setBusy(true);
    try { await action(); } catch (e) { setError(e instanceof Error ? e.message : "Request failed"); }
    finally { setBusy(false); }
  }

  async function saveToken() {
    const connected = await refresh(token);
    if (!connected) throw new Error("Could not connect with that token.");
    sessionStorage.setItem("voice-studio-token", token);
    setNotice("Connected to the local studio.");
  }

  async function createVoice() {
    if (!voiceFile) throw new Error("Choose an audio reference first.");
    const data = new FormData();
    data.set("name", name); data.set("reference_text", referenceText); data.set("consent_confirmed", String(consent)); data.set("file", voiceFile);
    const voice = await api<Voice>("/api/voices", token, { method: "POST", body: data });
    setName(""); setReferenceText(""); setVoiceFile(null); setConsent(false); setSelectedVoice(voice.id);
    await refresh(); setNotice("Authorized voice profile saved.");
  }

  async function synthesize() {
    const created = await api<{ job_id: string }>("/api/tts", token, { method: "POST", body: JSON.stringify({ voice_id: selectedVoice, text: speechText, speed }) });
    setJob({ id: created.job_id, kind: "speech", status: "queued", progress: 0, message: "Queued" });
  }

  async function renderStory() {
    const created = await api<{ job_id: string }>("/api/stories", token, {
      method: "POST", body: JSON.stringify({ title: storyTitle, speed, lines: lines.map(l => ({ ...l, emotion: l.emotion || null })) }),
    });
    setJob({ id: created.job_id, kind: "story", status: "queued", progress: 0, message: "Queued" });
  }

  async function renderVideo() {
    if (!avatarFile || !videoAudioId) throw new Error("Choose an audio artifact and an image.");
    const data = new FormData(); data.set("audio_artifact_id", videoAudioId); data.set("image", avatarFile);
    const result = await api<{ artifact: Artifact; lip_sync: boolean; note: string }>("/api/render/static-avatar", token, { method: "POST", body: data });
    await refresh(); setNotice(result.note);
  }

  async function removeVoice(voiceId: string) {
    await api(`/api/voices/${voiceId}`, token, { method: "DELETE" });
    if (selectedVoice === voiceId) setSelectedVoice("");
    await refresh(); setNotice("Voice profile and linked generated artifacts deleted.");
  }

  async function preview(item: Artifact) {
    const url = await downloadUrl(`/api/artifacts/${item.id}/download`, token);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(url);
  }

  async function download(item: Artifact) {
    const url = await downloadUrl(`/api/artifacts/${item.id}/download`, token);
    const a = document.createElement("a"); a.href = url; a.download = item.filename; a.click(); URL.revokeObjectURL(url);
  }

  const nav: [Tab, string][] = [["overview", "Overview"], ["voices", "Voice library"], ["studio", "Speech studio"], ["story", "Story editor"], ["avatar", "Avatar video"]];

  return <main className="shell">
    <aside className="sidebar">
      <div className="brand"><span className="brand-mark">V</span><div><b>Voice Studio</b><small>private workspace</small></div></div>
      <div className="nav-label">WORKSPACE</div>
      <nav>{nav.map(([key, label]) => <button key={key} className={tab === key ? "nav-item active" : "nav-item"} onClick={() => setTab(key)}><span className="nav-dot" />{label}</button>)}</nav>
      <div className="sidebar-bottom"><span className="privacy-dot" /> Local files stay on this device <small>Consent required for every voice profile.</small></div>
    </aside>
    <section className="main">
      <header className="topbar"><div><span className="eyebrow">VOICE & STORY WORKSPACE</span><h1>{nav.find(([key]) => key === tab)?.[1]}</h1></div><div className="connection"><i className={health?.status === "ok" ? "online" : "offline"} />{health?.status === "ok" ? "API online" : "API offline"}</div></header>
      <div className="content">
        {error && <div className="alert error" role="alert">{error}<button onClick={() => setError("")}>×</button></div>}
        {notice && <div className="alert success" role="status">{notice}<button onClick={() => setNotice("")}>×</button></div>}
        {!token && <section className="card token-card"><div><span className="eyebrow">LOCAL ACCESS</span><h2>Connect your local studio</h2><p>Paste the bearer token set in <code>VOICE_STUDIO_API_TOKEN</code>. It is kept only for this browser session.</p></div><div className="token-row"><input type="password" value={token} onChange={e => setToken(e.target.value)} placeholder="Local API token"/><button className="button primary" onClick={() => void withBusy(saveToken)} disabled={busy || !token}>Connect</button></div></section>}

        {tab === "overview" && <>
          <section className="hero"><div><span className="eyebrow">YOUR CREATIVE DESK</span><h2>Make a voice, then give it a story.</h2><p>Prepare authorized voice references, generate speech, and assemble dialogue into a playable narration.</p><button className="button light" onClick={() => setTab("studio")}>Create speech <span>↗</span></button></div><div className="hero-orbit"><div className="orbit orbit-one"/><div className="orbit orbit-two"/><div className="sound-bars">{Array.from({length: 21}, (_, i) => <i key={i} style={{ height: `${18 + ((i * 19) % 50)}px` }}/>)}</div><div className="play-dot">▶</div></div></section>
          <div className="stat-grid"><Stat label="Voice profiles" value={String(voices.length).padStart(2, "0")} detail="consent recorded"/><Stat label="Audio renders" value={String(artifacts.filter(a => a.kind === "audio").length).padStart(2, "0")} detail="saved privately"/><Stat label="Language engine" value="EN" detail="English verified only"/></div>
          <section className="card"><div className="section-heading"><div><span className="eyebrow">CAPABILITIES</span><h2>Available in this workspace</h2></div><span className="pill">Local inference</span></div><div className="cap-grid"><Capability icon="01" title="Speech synthesis" body="F5-TTS v1 Base adapter with consented reference audio."/><Capability icon="02" title="Character dialogue" body="Assign lines to voice profiles and export a single story track."/><Capability icon="03" title="Static avatar video" body="Create an image-and-audio MP4. This fallback does not animate the mouth."/></div></section>
          <section className="notice-card"><b>Model and device status</b><p>Device: {String(health?.device ?? "checking")}. CUDA: {health?.cuda_available ? "available" : "not available"}. A local base checkpoint is {health?.local_checkpoint_available ? "present" : "missing"}. Fine-tuned checkpoint: {health?.trained_voice_checkpoint_available ? "present" : "not trained"}.</p></section>
        </>}

        {tab === "voices" && <div className="two-col">
          <section className="card"><div className="section-heading"><div><span className="eyebrow">VOICE LIBRARY</span><h2>Add a speaker</h2></div><span className="step">01 / CONSENT</span></div><p className="muted">Use your own voice or a recording you have permission to use. Audio is stored privately on this device.</p><label className="field">Profile name<input value={name} onChange={e => setName(e.target.value)} placeholder="e.g. My narration voice" maxLength={80}/></label><label className="field">Reference transcript<textarea value={referenceText} onChange={e => setReferenceText(e.target.value)} placeholder="Type the words spoken in the reference clip" rows={4} maxLength={1200}/></label><label className="upload"><input type="file" accept="audio/*" onChange={e => setVoiceFile(e.target.files?.[0] ?? null)}/><span className="upload-icon">＋</span><b>{voiceFile?.name ?? "Choose a voice recording"}</b><small>WAV, MP3, M4A, FLAC · up to 20 MB</small></label><label className="check"><input type="checkbox" checked={consent} onChange={e => setConsent(e.target.checked)}/><span>I confirm that I am the speaker or have the speaker’s authorization to create and use this voice profile.</span></label><button className="button primary full" disabled={busy || !token || !name || !referenceText || !voiceFile || !consent} onClick={() => void withBusy(createVoice)}>{busy ? "Saving…" : "Save authorized voice"}</button></section>
          <section className="card"><div className="section-heading"><div><span className="eyebrow">SAVED PROFILES</span><h2>Your speakers</h2></div><span className="count">{voices.length}</span></div>{voices.length === 0 ? <Empty title="No voices yet" body="Add an authorized voice to get started."/> : <div className="voice-list">{voices.map(v => <div className="voice-row" key={v.id}><div className="voice-avatar">{v.name.slice(0,1).toUpperCase()}</div><div className="voice-details"><b>{v.name}</b><small>{v.duration_seconds.toFixed(1)} seconds · consent confirmed</small></div><button className="icon-button danger" title="Delete voice and linked audio" onClick={() => void withBusy(() => removeVoice(v.id))}>⌫</button></div>)}</div>}<div className="privacy-note"><b>Remove a profile anytime</b><span>Deleting it also removes generated audio linked to that profile.</span></div></section>
        </div>}

        {tab === "studio" && <div className="two-col studio-layout">
          <section className="card"><div className="section-heading"><div><span className="eyebrow">TEXT TO SPEECH</span><h2>Shape the delivery</h2></div><span className="step">ENGLISH</span></div><label className="field">Voice profile<select value={selectedVoice} onChange={e => setSelectedVoice(e.target.value)}><option value="">Choose a voice</option>{voices.map(v => <option value={v.id} key={v.id}>{v.name}</option>)}</select></label><label className="field">Script<textarea value={speechText} onChange={e => setSpeechText(e.target.value)} rows={8} maxLength={2000} placeholder="Write a short line for your narration…"/><small className="counter">{speechText.length} / 2,000</small></label><label className="field range-field"><span>Speaking speed <b>{speed.toFixed(2)}×</b></span><input type="range" min="0.7" max="1.3" step="0.05" value={speed} onChange={e => setSpeed(Number(e.target.value))}/><span className="range-ends"><small>Slower</small><small>Faster</small></span></label><button className="button primary full" onClick={() => void withBusy(synthesize)} disabled={busy || !token || !selectedVoice || !speechText.trim()}>{busy ? "Starting render…" : "Generate speech"}<span>↗</span></button><p className="fine-print">The generated audio is synthetic. Review pronunciation before sharing.</p></section>
          <div className="stack"><JobCard job={job}/><ArtifactPanel items={artifacts} onPreview={preview} onDownload={download}/></div>
        </div>}

        {tab === "story" && <section className="card"><div className="section-heading"><div><span className="eyebrow">MULTI-CHARACTER STORY</span><h2>Build a scene</h2></div><span className="step">EDITABLE LINES</span></div><p className="muted">Write original dialogue, assign each line to a consented speaker, and render the scene as a single audio track. Emotion tags are saved as notes; they do not change vocal delivery.</p><label className="field">Story title<input value={storyTitle} onChange={e => setStoryTitle(e.target.value)} maxLength={120}/></label><div className="story-lines">{lines.map((line, i) => <div className="story-line" key={i}><div className="line-index">{String(i + 1).padStart(2, "0")}</div><div className="line-fields"><div className="line-top"><select value={line.kind} onChange={e => setLines(lines.map((x,j) => j === i ? {...x, kind:e.target.value as Line["kind"]} : x))}><option value="dialogue">Dialogue</option><option value="narration">Narration</option><option value="pause">Pause</option></select>{line.kind !== "pause" && <select value={line.voice_id} onChange={e => setLines(lines.map((x,j) => j === i ? {...x,voice_id:e.target.value} : x))}><option value="">Choose speaker</option>{voices.map(v => <option key={v.id} value={v.id}>{v.name}</option>)}</select>}<button className="icon-button" title="Remove line" onClick={() => setLines(lines.filter((_,j) => j !== i))}>×</button></div>{line.kind === "pause" ? <label className="pause-input">Pause duration (ms)<input type="number" min="0" max="10000" step="100" value={line.pause_ms} onChange={e => setLines(lines.map((x,j) => j === i ? {...x,pause_ms:Number(e.target.value)} : x))}/></label> : <><textarea value={line.text} onChange={e => setLines(lines.map((x,j) => j === i ? {...x,text:e.target.value} : x))} rows={2} maxLength={2000} placeholder="Write this character’s line…"/><input className="emotion-input" value={line.emotion} onChange={e => setLines(lines.map((x,j) => j === i ? {...x,emotion:e.target.value} : x))} placeholder="Emotion tag (optional)" maxLength={40}/></>}</div></div>)}</div><div className="story-actions"><button className="button secondary" onClick={() => setLines([...lines, emptyLine()])} disabled={lines.length >= 100}>＋ Add line</button><button className="button primary" onClick={() => void withBusy(renderStory)} disabled={busy || !token || voices.length === 0}>{busy ? "Queueing…" : "Render story audio"}<span>↗</span></button></div><JobCard job={job}/></section>}

        {tab === "avatar" && <div className="two-col"><section className="card"><div className="section-heading"><div><span className="eyebrow">AUDIO TO VIDEO</span><h2>Make a still portrait video</h2></div><span className="step">FFMPEG</span></div><p className="muted">The current fallback places one authorized image on screen for the length of an audio render. It does not generate lip movement.</p><label className="field">Audio artifact<select value={videoAudioId} onChange={e => setVideoAudioId(e.target.value)}><option value="">Choose rendered audio</option>{artifacts.filter(a => a.kind === "audio").map(a => <option key={a.id} value={a.id}>{a.filename}</option>)}</select></label><label className="upload"><input type="file" accept="image/png,image/jpeg,image/webp" onChange={e => setAvatarFile(e.target.files?.[0] ?? null)}/><span className="upload-icon">▧</span><b>{avatarFile?.name ?? "Choose an authorized character image"}</b><small>PNG, JPEG, WebP · up to 20 MB</small></label><button className="button primary full" onClick={() => void withBusy(renderVideo)} disabled={busy || !token || !videoAudioId || !avatarFile}>{busy ? "Rendering video…" : "Assemble MP4"}</button><div className="blocked-model"><b>Lip-sync models are not installed</b><span>MuseTalk and LivePortrait require separate model weights and GPU setup. No lip-sync result is claimed here.</span></div></section><div className="stack"><ArtifactPanel items={artifacts.filter(a => a.kind === "video")} onPreview={preview} onDownload={download}/>{previewUrl && <video className="media-preview" controls src={previewUrl}/>}</div></div>}

        {previewUrl && tab !== "avatar" && <section className="card preview-card"><div className="section-heading"><h2>Audio preview</h2><button className="icon-button" onClick={() => { URL.revokeObjectURL(previewUrl); setPreviewUrl(""); }}>×</button></div><audio controls src={previewUrl}/></section>}
        <footer>Voice Studio · local-first · synthetic audio should be clearly labeled when published</footer>
      </div>
    </section>
  </main>;
}

function Stat({ label, value, detail }: { label: string; value: string; detail: string }) { return <div className="stat"><small>{label}</small><strong>{value}</strong><span>{detail}</span></div>; }
function Capability({ icon, title, body }: { icon: string; title: string; body: string }) { return <div className="capability"><span>{icon}</span><b>{title}</b><p>{body}</p></div>; }
function Empty({ title, body }: { title: string; body: string }) { return <div className="empty"><div>◌</div><b>{title}</b><span>{body}</span></div>; }
function JobCard({ job }: { job: Job | null }) { if (!job) return <section className="card job-card"><span className="eyebrow">RENDER STATUS</span><Empty title="Ready when you are" body="Start a generation to see its progress here."/></section>; return <section className="card job-card"><div className="section-heading"><div><span className="eyebrow">RENDER STATUS</span><h2>{job.status === "completed" ? "Ready to review" : job.status === "failed" ? "Render stopped" : "Working on it"}</h2></div><span className={`pill ${job.status}`}>{job.status}</span></div><p className="muted">{job.message}{job.error ? ` · ${job.error}` : ""}</p><div className="progress"><i style={{width:`${job.progress}%`}}/></div><div className="progress-meta"><span>{job.kind}</span><b>{job.progress}%</b></div></section>; }
function ArtifactPanel({ items, onPreview, onDownload }: { items: Artifact[]; onPreview: (a: Artifact) => void; onDownload: (a: Artifact) => void }) { return <section className="card"><div className="section-heading"><div><span className="eyebrow">YOUR FILES</span><h2>Recent renders</h2></div><span className="count">{items.length}</span></div>{items.length === 0 ? <Empty title="No renders yet" body="Finished audio and video appear here."/> : <div className="artifact-list">{items.slice(0,8).map(item => <div className="artifact-row" key={item.id}><div className="artifact-icon">{item.kind === "video" ? "▷" : "♫"}</div><div className="artifact-info"><b>{item.filename}</b><small>{(item.size_bytes / 1024 / 1024).toFixed(1)} MB · {new Date(item.created_at).toLocaleDateString()}</small></div><button className="icon-button" title="Preview" onClick={() => void onPreview(item)}>▶</button><button className="icon-button" title="Download" onClick={() => void onDownload(item)}>↓</button></div>)}</div>}</section>; }
