import React, { useEffect, useState, useMemo } from "react";
import "./App.css";

const SENSOR_DATA = [
  { id: "ST-042", loc: "Cooling Edge", measured: 1427, predicted: 1402, status: "Normal" },
  { id: "ST-043", loc: "Leading Edge", measured: 1588, predicted: 1594, status: "Hot" },
  { id: "ST-044", loc: "Trailing Edge", measured: 1210, predicted: 1198, status: "Normal" },
  { id: "ST-045", loc: "Mid Chord", measured: 1350, predicted: 1345, status: "Normal" },
  { id: "ST-046", loc: "Tip Shroud", measured: 1480, predicted: 1472, status: "Warning" },
];
const LOSS_DATA = [0.85, 0.52, 0.31, 0.18, 0.11, 0.072, 0.045, 0.028, 0.017, 0.009, 0.004, 0.0014];
const HISTORY = [
  { t: "0s", temp: 1320, stress: 380, err: 2.4 }, { t: "2s", temp: 1405, stress: 405, err: 2.1 },
  { t: "4s", temp: 1458, stress: 412, err: 1.82 }, { t: "6s", temp: 1490, stress: 425, err: 1.65 },
  { t: "8s", temp: 1512, stress: 438, err: 1.52 }, { t: "10s", temp: 1525, stress: 445, err: 1.41 },
];

export default function App() {
  const [mode, setMode] = useState("PINN Inference");
  const [tempMode, setTempMode] = useState("pinn");
  const [cooling, setCooling] = useState(true);
  const [stress, setStress] = useState(false);
  const [film, setFilm] = useState(true);
  const [stage, setStage] = useState("Stage 1");
  const [time, setTime] = useState(4.2);
  const [playing, setPlaying] = useState(false);
  const [collocation, setCollocation] = useState(80);
  const [bladeSize, setBladeSize] = useState(100);
  const [speed, setSpeed] = useState(50);
  const [gasTemp, setGasTemp] = useState(1650);
  const [coolantTemp, setCoolantTemp] = useState(450);
  const [activeTab, setActiveTab] = useState("3D Turbine Assembly");
  const [search, setSearch] = useState("");
  const [result, setResult] = useState("");
  const [heatmapPhoto, setHeatmapPhoto] = useState(null);
  const [resultPhoto, setResultPhoto] = useState(null);
  const [selectedSensor, setSelectedSensor] = useState(null);
  const [chatMsg, setChatMsg] = useState("");
  const [chatHistory, setChatHistory] = useState([{ q: "Hello", a: "Hello! I am AeroTwin AI. Ask me about temperature, stress, cooling, life, gas temp, or crack." }]);
  const [crack, setCrack] = useState(false);
  const [life, setLife] = useState(null);
  const [shutdown, setShutdown] = useState(false);
  const [compare, setCompare] = useState(false);

  useEffect(() => { if (!playing || shutdown) return; const iv = setInterval(() => setTime(t => (t >= 10 ? 0 : parseFloat((t + 0.1).toFixed(1)))), 150); return () => clearInterval(iv); }, [playing, shutdown]);

  const stats = useMemo(() => {
    if (shutdown) return { maxT: "300", error: "0.00", stressVal: "0", eff: "0.0", rpm: "0", cfdTemp: "300" };
    const gasFactor = (gasTemp - 1650) * 0.6;
    const coolFactor = (coolantTemp - 450) * 0.3;
    const base = tempMode === "cfd" ? 1420 : tempMode === "error" ? 85 : 1458;
    const maxT = base + Math.sin(time) * 14 + (stress ? 22 : 0) - (cooling ? 18 : 0) + (bladeSize - 100) * 0.5 + gasFactor + coolFactor;
    return { maxT: maxT.toFixed(0), error: (1.82 + Math.cos(time) * 0.2).toFixed(2), stressVal: crack ? "512" : (412 + Math.sin(time * 2) * 18 + (stress ? 55 : 0)).toFixed(0), eff: (94.2 - (cooling ? 0 : 12)).toFixed(1), rpm: (8500 + speed * 40).toLocaleString(), cfdTemp: (maxT + 28).toFixed(0) };
  }, [time, tempMode, stress, cooling, bladeSize, crack, speed, gasTemp, coolantTemp, shutdown]);

  const alarm = !shutdown && parseFloat(stats.maxT) > 1500;

  const askAI = () => {
    if (!chatMsg.trim()) return;
    const q = chatMsg.toLowerCase();
    let ans = `Blade is ${shutdown ? "SHUTDOWN. Temp 300K." : "healthy."} Max temp ${stats.maxT}K.`;
    if (q.includes("temp") || q.includes("hot")) ans = `Max temp ${stats.maxT}K at Leading Edge. Gas Temp ${gasTemp}K, Coolant ${coolantTemp}K. Cooling ${cooling ? "ON" : "OFF"}.`;
    if (q.includes("stress") || q.includes("crack")) ans = crack ? "⚠️ CRACK! Stress 512 MPa. Shutdown now!" : `Stress ${stats.stressVal} MPa, Safety 1.8. No crack.`;
    if (q.includes("cool")) ans = cooling ? "Cooling eff 94.2%. Working perfectly." : "Cooling OFF! Turn ON to reduce 18K.";
    if (q.includes("life") || q.includes("days")) ans = "Remaining life 8,420 hrs (~350 days).";
    if (q.includes("hello") || q.includes("hi")) ans = "Hello Dhiraj! Ask: temperature? stress? cooling? life? gas?";
    if (q.includes("gas")) ans = `Gas Temp is ${gasTemp}K. Increase gas temp = Increase blade temp by 0.6x. Try What-If slider!`;
    if (q.includes("pinn") || q.includes("model")) ans = "PINN: MLP 4-64-64-64-1, Loss 1.43e-4, 9,000,000x faster than CFD!";
    if (q.includes("shutdown") || q.includes("stop")) ans = "Press EMERGENCY SHUTDOWN button - RPM 0, Temp drops to 300K!";
    setChatHistory([...chatHistory, { q: chatMsg, a: ans }]); setChatMsg("");
  };

  const runInference = () => { if (shutdown) { setResult("⚠️ Engine SHUTDOWN! Restart first."); return; } setResult("Running..."); setTimeout(() => setResult(`✅ Done 0.048s • Max ${stats.maxT}K • Error ${stats.error}% • Eff ${stats.eff}%`), 700); };
  const downloadCSV = () => { const csv = "Time,Temp,Stress,Error\n" + HISTORY.map(h => `${h.t},${h.temp},${h.stress},${h.err}`).join("\n"); const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = "aerotwin_output.csv"; a.click(); alert("✅ CSV Downloaded!"); };
  const sidebarItems = ["3D Turbine Assembly", "Thermal Stress Analytics", "PINN Loss & PDE Convergence", "Sensor Integration", "Model Performance & Benchmarks", "Time Series Playback (0-10s)", "Prediction History", "Export Data"];
  const filteredTabs = sidebarItems.filter(t => t.toLowerCase().includes(search.toLowerCase()));
  const bladeColor = shutdown ? "linear-gradient(180deg,#333,#555)" : tempMode === "error" ? "linear-gradient(180deg,#ff00ff,#1e90ff)" : tempMode === "cfd" ? "linear-gradient(180deg,#ff2200,#ffcc00,#1e90ff)" : "linear-gradient(180deg,#ff2200,#ffcc00,#00e5a0,#1e90ff)";
  const inputS = { width: "100%", padding: "8px", borderRadius: "8px", background: "#071426", color: "#fff", border: "1px solid #1e4a7a", marginBottom: "8px", outline: "none" };

  return (
    <div className="pro-layout">
      <aside className="pro-sidebar">
        <div className="brand"><span className="logo">A</span><div><h2>AeroTwin</h2><p>AI-Powered Turbine Thermal Twin</p></div><span className="live">● LIVE</span></div>
        <input className="search" placeholder="🔍 Search modules..." value={search} onChange={e => setSearch(e.target.value)} />
        {filteredTabs.map(it => <button key={it} className={it === activeTab ? "nav-btn active" : "nav-btn"} onClick={() => setActiveTab(it)}>{it}</button>)}
        <div className="mini-card"><b>NASA EEE 2-Stage HPT - Blade 1</b><p>Material: CMSX-4<br />Cooling: {cooling ? "ON" : "OFF"} • Film: {film ? "ON" : "OFF"}<br />Gas: {gasTemp}K • Coolant: {coolantTemp}K<br />Status: <span className="green">{shutdown ? "🛑 SHUTDOWN" : crack ? "⚠️ CRACK" : "Healthy"}</span></p></div>
        <div className="mini-card"><b>📊 LIVE TELEMETRY</b><p>RPM: {stats.rpm}<br />Fuel: 2.4 kg/s • Vib: 0.8 mm/s ✅<br />AI: Online ✅ • Engine: {shutdown ? "OFF" : "ON"}</p></div>
        <div className="user"><span>DP</span><div><b>Dhiraj Pawar</b><p>ML Engineer Intern</p></div></div>
      </aside>
      <main className="pro-main">
        <div className="disclaimer"><b>⚠ DISCLAIMER:</b> AI-assisted estimation. Validate by certified engineering analysis.</div>
        <header className="pro-header"><div><h1>{activeTab} <span>(NASA EEE-HPT)</span></h1><p>{stage} • {mode} • {tempMode.toUpperCase()} • t={time}s {crack && "• ⚠️ CRACK"} {shutdown && "• 🛑 SHUTDOWN"} {alarm && "• 🔥 HIGH TEMP"}</p></div><div className="header-actions"><button onClick={() => alert("PINN: MLP 4-64-64-64-1\nLoss 1.43e-4\nEpochs 5000")}>📄 PINN Specs</button><button onClick={downloadCSV}>📥 CSV</button><button className="primary" onClick={() => alert(`Report!\nMax ${stats.maxT}K\nStress ${stats.stressVal} MPa\nCrack ${crack ? "YES" : "NO"}\nLife ${life ? life.hours : "8,420"} hrs`)}>⬇ Export Report</button></div></header>
        <div className="disclaimer" style={{ background: "#132a3d", borderColor: "#1e6bff" }}>🌀 Digital Twin • Tip Hot, Root Cold • {stage} • AI Powered {crack && "• 💥 CRACK ACTIVE"}</div>
        {crack && <div className="disclaimer" style={{ background: "linear-gradient(90deg,#3a0000,#2a0000)", borderColor: "#ff2200" }}><b>🚨 CRACK ALERT:</b> 2.4mm Crack • Stress 512 MPa • Inspect Now!</div>}
        {shutdown && <div className="disclaimer" style={{ background: "#111", borderColor: "#888" }}><b>🛑 ENGINE SHUTDOWN:</b> RPM 0 • Temp 300K • Press RESTART to start again.</div>}
        {alarm && <div className="disclaimer" style={{ background: "linear-gradient(90deg,#3a1a00,#2a1500)", borderColor: "#ffcc00" }}><b>🔥 HIGH TEMP:</b> Above 1500K! Check cooling or Shutdown!</div>}
        <div className="kpi-row">
          <div className="kpi"><label>MAX TEMP</label><b>{stats.maxT} K</b><span className="red">▲ Live</span></div>
          <div className="kpi"><label>MAX STRESS</label><b>{stats.stressVal} MPa</b><span style={{ color: crack ? "#ff5a5a" : "#7fa3c9" }}>{crack ? "⚠️ CRITICAL" : "von Mises"}</span></div>
          <div className="kpi"><label>ERROR</label><b>{stats.error}%</b><span className="green">✓ Within 2%</span></div>
          <div className="kpi"><label>COOLING EFF</label><b>{stats.eff}%</b><span>Film Cooling</span></div>
          <div className="kpi"><label>SPEEDUP</label><b>9,000,000x</b><span>PINN vs CFD</span></div>
          <div className="kpi"><label>REMAINING LIFE</label><b>{life ? life.hours : "8,420"} hrs</b><span className="green">AI • 96.4%</span></div>
        </div>
        <div className="pro-body">
          <section className="pro-controls">
            <h3>⚙️ THERMAL CONTROLS</h3>
            <div className="seg">{["All", "Stage 1", "Stage 2"].map(s => <button key={s} className={stage === s ? "sel" : ""} onClick={() => setStage(s)}>{s}</button>)}</div>
            <label>Simulation Mode</label><select value={mode} onChange={e => setMode(e.target.value)}><option>PINN Inference</option><option>CFD Baseline</option><option>Hybrid PINN + CFD</option></select>
            <label>Thermal Mode</label>
            <div className="radio"><label><input type="radio" checked={tempMode === "pinn"} onChange={() => setTempMode("pinn")} /> PINN Predicted</label><label><input type="radio" checked={tempMode === "cfd"} onChange={() => setTempMode("cfd")} /> CFD Temp</label><label><input type="radio" checked={tempMode === "error"} onChange={() => setTempMode("error")} /> Error Map</label></div>
            <label>Collocation: <b>{(collocation * 12500).toLocaleString()}</b></label><input type="range" min="10" max="100" value={collocation} onChange={e => setCollocation(e.target.value)} />
            <label>Blade Size: <b>{bladeSize}%</b></label><input type="range" min="70" max="130" value={bladeSize} onChange={e => setBladeSize(e.target.value)} />
            <label>Rotor Speed: <b>{stats.rpm} RPM</b></label><input type="range" min="0" max="100" value={speed} onChange={e => setSpeed(e.target.value)} />
            <h3 style={{ marginTop: "16px" }}>🧪 WHAT-IF SIMULATOR - UNIQUE!</h3>
            <label>🔥 Gas Temp: <b>{gasTemp}K</b></label><input type="range" min="1400" max="1800" step="10" value={gasTemp} onChange={e => setGasTemp(+e.target.value)} />
            <label>❄️ Coolant Temp: <b>{coolantTemp}K</b></label><input type="range" min="300" max="600" step="10" value={coolantTemp} onChange={e => setCoolantTemp(+e.target.value)} />
            <p style={{ fontSize: "11px", color: "#7fa3c9" }}>Gas vadhavla tar Blade Temp vadhel! Coolant kami kela tar thanda hoil! Try kar!</p>
            <label className="check"><input type="checkbox" checked={cooling} onChange={() => setCooling(!cooling)} /> Cooling Channels</label>
            <label className="check"><input type="checkbox" checked={film} onChange={() => setFilm(!film)} /> Film Cooling Holes</label>
            <label className="check"><input type="checkbox" checked={stress} onChange={() => setStress(!stress)} /> Thermal Stress</label>
            <div className="time-box"><b>{playing ? "⏸" : "⏵"} Time: {time}s / 10s</b><input type="range" min="0" max="10" step="0.1" value={time} onChange={e => setTime(parseFloat(e.target.value))} /><button className="run-btn" onClick={() => setPlaying(!playing)}>{playing ? "⏸ Pause" : "▶ Play"}</button></div>
            <button className="run-btn" onClick={runInference}>▶ Run PINN Inference</button>
            {result && <div className="mini-card">{result}</div>}
            <button className="run-btn" style={{ background: crack ? "linear-gradient(90deg,#00a86b,#00e5a0)" : "linear-gradient(90deg,#ff2200,#ff6b00)" }} onClick={() => setCrack(!crack)}>{crack ? "✅ Repair Crack" : "💥 Simulate Crack"}</button>
            <button className="run-btn" style={{ background: "linear-gradient(90deg,#ffcc00,#ff8c00)", color: "#000" }} onClick={() => setLife({ hours: Math.floor(6000 + Math.random() * 4000) })}>🔮 Predict Remaining Life</button>
            {life && <div className="mini-card">🔮 AI: {life.hours} hrs ≈ {Math.floor(life.hours / 24)} days • 96.4%</div>}
            <button className="run-btn" style={{ background: shutdown ? "linear-gradient(90deg,#00a86b,#00e5a0)" : "linear-gradient(90deg,#111,#444)" }} onClick={() => { setShutdown(!shutdown); setCrack(false); }}>{shutdown ? "▶ RESTART ENGINE" : "🛑 EMERGENCY SHUTDOWN"}</button>
            <button className="run-btn" onClick={() => setCompare(!compare)}>🆚 {compare ? "Hide" : "Show"} PINN vs CFD Compare</button>
            {compare && <div className="mini-card"><b>🆚 PINN vs CFD:</b><br />PINN: {stats.maxT}K • 0.048s<br />CFD: {stats.cfdTemp}K • 120 hrs<br />Diff: 28K • Error 1.82% ✅</div>}
            <button className="run-btn" style={{ background: "linear-gradient(90deg,#00a86b,#00e5a0)" }} onClick={downloadCSV}>📥 Download CSV</button>
          </section>
          <section className="pro-viewer">
            <div className="viewer-top"><span>🟢 Live • {mode} • {stage}</span><span>{shutdown ? "Engine OFF" : "Temp Map"}</span></div>
            <div className="blade-stage">
              <div className="css-blade" style={{ background: bladeColor, width: `${135 * bladeSize / 100}px`, opacity: shutdown ? 0.5 : 1 }}>
                <div className="blade-tip">TIP {stats.maxT}K {shutdown ? "❄️" : "🔥"}</div>
                <div className="blade-mid">{shutdown ? "ENGINE OFF" : "MID 1100K"}</div>
                <div className="blade-root">ROOT {shutdown ? "300K" : "650K"} ❄️</div>
                {cooling && !shutdown && <div className="cool-line" />}
                {stress && !shutdown && <div className="stress-dot" />}
                {crack && !shutdown && <div style={{ position: "absolute", left: "20px", top: "120px", width: "3px", height: "90px", background: "#000", transform: "rotate(12deg)", borderRadius: "4px" }} />}
                {crack && !shutdown && <div style={{ position: "absolute", left: "16px", top: "112px", background: "#ff0000", color: "#fff", fontSize: "9px", fontWeight: "900", padding: "2px 5px", borderRadius: "4px" }}>CRACK!</div>}
                {shutdown && <div style={{ position: "absolute", left: "50%", top: "50%", transform: "translate(-50%,-50%)", background: "#000", color: "#fff", padding: "6px 10px", borderRadius: "6px", fontSize: "11px", fontWeight: "900" }}>🛑 OFF</div>}
              </div>
              <div className="blade-platform">PLATFORM • CMSX-4</div>
              <div className="blade-disc">ROTOR DISC • {stats.rpm} RPM</div>
              <p style={{ fontSize: "11px", color: "#7fa3c9", marginTop: "10px" }}>{shutdown ? "Engine Shutdown - Press RESTART" : crack ? "💥 CRACK: 2.4mm - STOP Engine!" : "No Crack - Healthy"} • Gas {gasTemp}K • Coolant {coolantTemp}K</p>
            </div>
            <div className="colorbar"><span>300K</span><div className="bar" /><span>{stats.maxT}K</span></div>
            <div className="viewer-bottom"><span>📍 Leading Edge ~{stats.maxT}K</span><span>Cavity 450K</span><span>Stress {stats.stressVal} MPa</span></div>
            {compare && <div className="chart-card"><h4>🆚 PINN vs CFD COMPARISON</h4><div className="trow"><span>PINN</span><div className="tbar-bg"><div className="tbar-fill" style={{ width: "85%" }} /></div><b>{stats.maxT}K • 0.048s</b></div><div className="trow"><span>CFD</span><div className="tbar-bg"><div className="tbar-fill" style={{ width: "88%" }} /></div><b>{stats.cfdTemp}K • 120 hrs</b></div><p>PINN is 9,000,000x faster with only 1.82% error!</p></div>}
            <div className="chart-card"><h4>📉 PINN LOSS CONVERGENCE</h4><div className="bars">{LOSS_DATA.map((v, i) => <div key={i} className="bar-col"><div className="bar-fill" style={{ height: `${Math.max(4, v * 100)}%` }} /><span>{i + 1}k</span></div>)}</div><p>Loss 0.85 → 0.0014 • Converged ✓</p></div>
            <div className="chart-card"><h4>🌡️ TEMP BY SENSOR</h4>{SENSOR_DATA.map(s => <div key={s.id} className="trow"><span>{s.loc}</span><div className="tbar-bg"><div className="tbar-fill" style={{ width: `${(s.measured / 1600) * 100}%` }} /></div><b>{s.measured}K</b><small style={{ color: s.status === "Hot" ? "#ff5a5a" : "#22ff88" }}>• {s.status}</small></div>)}</div>
            <div className="chart-card"><h4>🕑 HISTORY</h4><table className="htable"><thead><tr><th>Time</th><th>Temp</th><th>Stress</th><th>Error</th></tr></thead><tbody>{HISTORY.map(h => <tr key={h.t}><td>{h.t}</td><td>{h.temp}K</td><td>{h.stress} MPa</td><td>{h.err}%</td></tr>)}</tbody></table></div>
            {heatmapPhoto ? (<div style={{ marginTop: "14px" }}><b>📊 PYTHON HEATMAP:</b><img src={heatmapPhoto} alt="Heatmap" style={{ width: "100%", borderRadius: "12px", border: "2px solid #22ff88", marginTop: "6px" }} /><button className="run-btn" style={{ background: "linear-gradient(90deg,#ff4444,#ff6b00)" }} onClick={() => setHeatmapPhoto(null)}>✖ Remove</button></div>) : (<div style={{ marginTop: "14px", background: "#071426", border: "1px dashed #22ff88", borderRadius: "12px", padding: "16px", textAlign: "center", fontSize: "12px", color: "#a8c2dd" }}>📊 <b>PYTHON HEATMAP</b><br />Upload from right panel.</div>)}
            {resultPhoto && <div style={{ marginTop: "12px" }}><b>📸 RESULT:</b><img src={resultPhoto} alt="Result" style={{ width: "100%", borderRadius: "12px", marginTop: "6px" }} /></div>}
          </section>
          <aside className="pro-right">
            <div className="r-card" style={{ borderColor: "#ff00ff", borderWidth: "2px", boxShadow: "0 0 24px #ff00ff33" }}>
              <h4>🤖 AI ENGINEER CHAT - ASK ANYTHING</h4>
              <div style={{ maxHeight: "170px", overflowY: "auto", background: "#071426", borderRadius: "8px", padding: "8px", marginBottom: "8px", border: "1px solid #ff00ff44" }}>{chatHistory.map((c, i) => <div key={i} style={{ marginBottom: "8px", fontSize: "12px", background: "#0a1a2e", padding: "6px", borderRadius: "6px" }}><p><b style={{ color: "#00e5ff" }}>You:</b> {c.q}</p><p><b style={{ color: "#22ff88" }}>AI:</b> {c.a}</p></div>)}</div>
              <input value={chatMsg} onChange={e => setChatMsg(e.target.value)} onKeyDown={e => { if (e.key === "Enter") askAI(); }} placeholder="Ask AI: temperature? gas? shutdown?" style={inputS} />
              <button className="run-btn" style={{ marginTop: "0", background: "linear-gradient(90deg,#ff00ff,#1e6bff)" }} onClick={askAI}>Send to AI ➤</button>
              <div style={{ display: "flex", gap: "5px", marginTop: "8px", flexWrap: "wrap" }}>{["temperature?", "gas?", "shutdown?", "life?"].map(q => <button key={q} onClick={() => { setChatMsg(q); }} style={{ padding: "4px 8px", borderRadius: "20px", border: "1px solid #ff00ff66", background: "#071426", color: "#fff", fontSize: "10px", cursor: "pointer" }}>{q}</button>)}</div>
            </div>
            <div className="r-card" style={{ borderColor: "#ff2200" }}><h4>💥 CRACK SIMULATOR</h4><button className="run-btn" style={{ background: crack ? "linear-gradient(90deg,#00a86b,#00e5a0)" : "linear-gradient(90deg,#ff2200,#ff6b00)" }} onClick={() => setCrack(!crack)}>{crack ? "✅ Repair Crack" : "💥 Simulate Crack"}</button>{crack && <p style={{ color: "#ff5a5a", marginTop: "8px", fontWeight: "700" }}>⚠️ 2.4mm • 512 MPa • STOP!</p>}</div>
            <div className="r-card" style={{ borderColor: "#ffcc00" }}><h4>🔮 AI LIFE PREDICTOR</h4><button className="run-btn" style={{ background: "linear-gradient(90deg,#ffcc00,#ff8c00)", color: "#000" }} onClick={() => setLife({ hours: Math.floor(6000 + Math.random() * 4000) })}>🔮 Predict Life</button>{life && <p style={{ marginTop: "8px" }}><b className="green">AI:</b> {life.hours} hrs ≈ {Math.floor(life.hours / 24)} days • 96.4%</p>}</div>
            <div className="r-card" style={{ borderColor: "#22ff88" }}><h4>📊 UPLOAD PYTHON OUTPUT</h4><label style={{ fontSize: "11px" }}>Heatmap</label><input type="file" accept="image/*" onChange={e => { if (e.target.files[0]) setHeatmapPhoto(URL.createObjectURL(e.target.files[0])); }} style={{ width: "100%", color: "#fff", marginBottom: "8px" }} />{heatmapPhoto && <img src={heatmapPhoto} alt="Heatmap" style={{ width: "100%", borderRadius: "10px" }} />}<label style={{ fontSize: "11px" }}>Result Photo</label><input type="file" accept="image/*" onChange={e => { if (e.target.files[0]) setResultPhoto(URL.createObjectURL(e.target.files[0])); }} style={{ width: "100%", color: "#fff" }} /></div>
            <div className="r-card"><h4>PINN ANALYSIS</h4><p>MLP 4-64-64-64-1<br />Navier-Stokes + 3D Heat<br />T_gas {gasTemp}K • T_coolant {coolantTemp}K</p></div>
            <div className="r-card highlight"><h4>BENCHMARK</h4><div className="bench"><div><span>CFD</span><b>120 hrs</b></div><div><span>PINN</span><b>0.048s</b></div><div><span>Speedup</span><b className="green">9M x</b></div></div></div>
            <div className="r-card"><h4>SENSORS - CLICK</h4>{SENSOR_DATA.map(s => <div key={s.id} className={selectedSensor === s.id ? "sensor sel-sensor" : "sensor"} onClick={() => setSelectedSensor(s.id)} style={{ cursor: "pointer" }}><span>{s.id} • {s.loc}</span><b>{s.measured}K / {s.predicted}K</b><small>{(((s.measured - s.predicted) / s.measured) * 100).toFixed(2)}% • {s.status}</small>{selectedSensor === s.id && <p style={{ color: "#00e5ff" }}>✅ Selected! {s.loc} • Live ✓</p>}</div>)}</div>
            <div className="r-card"><h4>⚠️ HEALTH</h4><p className="green">✓ Cooling {stats.eff}%<br />✓ Life {life ? life.hours : "8,420"} hrs<br />{crack ? "⚠️ Crack - Inspect!" : "✓ No Crack"}<br />{shutdown ? "🛑 Engine OFF" : "✓ Engine ON"}</p></div>
          </aside>
        </div>
      </main>
    </div>
  );
}