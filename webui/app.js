// MicroDuck 控制台：多页面 + 实时状态 + 虚拟手柄 + 模型加载。
const $ = (id) => document.getElementById(id);

let enabled = false;       // 是否 enable
let driveMode = null;      // null / "twist"(手柄) / "phase"(custom动作)

// 官方走路模型（手柄移动用）。walk 槽默认装它；跑完 custom 动作后切回。
const WALK_MODEL = "/opt/robot/feetech-ft5-r5/models/1cbf8730eadd75a5704332c9f3c10f60/policy.onnx";

// ── 通用 RPC ──────────────────────────────────────────────
async function call(method, params) {
  try {
    const r = await fetch("/api/call", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ method, params: params || {} }),
    });
    const d = await r.json();
    if (!d.ok) { log(`✗ ${method}: ${d.error}`); return null; }
    return d.result;
  } catch (e) { log(`✗ ${method}: ${e}`); return null; }
}
async function drive(body) {
  try {
    const r = await fetch("/api/drive", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    return await r.json();
  } catch (e) { return { ok: false, error: String(e) }; }
}
function log(msg) {
  const el = $("log"); if (!el) return;
  el.textContent = `[${new Date().toLocaleTimeString()}] ${msg}\n` + el.textContent;
}

// ── 路由 ──────────────────────────────────────────────────
function route() {
  const page = (location.hash.replace("#/", "") || "overview");
  document.querySelectorAll(".page").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach((n) => n.classList.remove("active"));
  const sec = $("page-" + page), nav = document.querySelector(`.nav-item[data-page="${page}"]`);
  if (sec) sec.classList.add("active");
  if (nav) nav.classList.add("active");
  if (page === "models") loadModels();
}
window.addEventListener("hashchange", route);

// ── 总览状态 ──────────────────────────────────────────────
async function pollHealth() {
  const h = await call("robot.health");
  const c = $("conn");
  if (!h) { c.textContent = "robotd 未连接"; c.className = "err"; return; }
  c.textContent = "已连接"; c.className = "ok";
  $("s-health").innerHTML = h.healthy ? '<span class="pill ok">健康</span>' : '<span class="pill warn">降级</span>';
  if (h.battery) $("s-batt").textContent = `${h.battery.percent.toFixed(0)}% · ${h.battery.volts.toFixed(2)}V`;
  if (h.cpu_temp_c != null) $("s-cpu").textContent = `${h.cpu_temp_c.toFixed(0)}°C`;
  if (h.motors) $("s-temp").textContent = `${h.motors.max_c.toFixed(0)}°C`;
  if (h.control_loop) $("s-hz").textContent = `${h.control_loop.achieved_hz.toFixed(1)}Hz`;
  if (h.bus) $("s-bus").innerHTML = h.bus.consecutive_errors === 0 ? '<span class="pill ok">正常</span>' : '<span class="pill warn">有错</span>';
  if (h.imu) $("s-imu").innerHTML = h.imu.ready ? '<span class="pill ok">就绪</span>' : '<span class="pill warn">未就绪</span>';
}
async function pollState() {
  const p = await call("robot.policies");
  if (p) { enabled = !!p.enabled; $("s-posture").textContent = p.sitting ? "坐" : (p.homed ? "站立" : "—"); }
  $("s-driving").innerHTML = driveMode
    ? `<span class="pill ok">${driveMode === "twist" ? "手柄" : "自定义动作"}</span>` : '<span class="pill">无</span>';
  $("enable-state").textContent = enabled ? "已 enable" : "未 enable";
  $("enable-state").className = "pill" + (enabled ? " ok" : "");
  $("custom-state").textContent = driveMode === "phase" ? "运行中" : "未运行";
  $("custom-state").className = "pill" + (driveMode === "phase" ? " ok" : "");
  updateMotionEnabled();
}

// enable 后才放开手柄/custom
function updateMotionEnabled() {
  document.querySelectorAll("#gamepad .stick").forEach((s) => s.classList.toggle("disabled", !enabled));
  $("custom-select").disabled = !enabled;
  $("btn-custom-run").disabled = !enabled;
  $("btn-custom-stop").disabled = !enabled;
}

// ── 准备按钮 ──────────────────────────────────────────────
function setupPrep() {
  $("btn-init").onclick = async () => { log("① 站立 init"); const r = await call("robot.init"); if (r !== null) log("✓ 已站立"); setTimeout(pollState, 500); };
  $("btn-enable").onclick = async () => {
    log("② 进入 enable（walk 槽为官方走路模型，手柄控制移动）");
    const r = await call("robot.enable", { on: true });
    if (r !== null) { enabled = true; log("✓ 已 enable，手柄可控制移动"); await drive({ action: "twist" }); driveMode = "twist"; }
    pollState();
  };
  $("btn-off").onclick = async () => {
    await drive({ action: "stop" }); driveMode = null;
    log("退出 enable"); const r = await call("robot.enable", { on: false });
    if (r !== null) { enabled = false; log("✓ 已退出"); } pollState();
  };
  $("btn-relax").onclick = async () => {
    if (!confirm("确定卸力？机器人会软下来，注意扶稳/垫高。")) return;
    await drive({ action: "stop" }); driveMode = null;
    log("卸力 relax"); const r = await call("robot.relax");
    if (r !== null) { enabled = false; log("✓ 已卸力"); } pollState();
  };
}

// ── 虚拟摇杆 ──────────────────────────────────────────────
// 左摇杆：ly→vx(前后，上为前)、lx→vy(左右，左为+)；右摇杆：rx→vyaw(左转为+)
let twist = { vx: 0, vy: 0, vyaw: 0 };
function sendTwist() { if (enabled) drive({ action: "set", vx: twist.vx, vy: twist.vy, vyaw: twist.vyaw }); }

function setupStick(stickId, knobId, onMove) {
  const stick = $(stickId), knob = $(knobId);
  let active = false, rect = null;
  const R = 45; // 旋钮最大位移半径(px)
  function pos(clientX, clientY) {
    let dx = clientX - (rect.left + rect.width / 2);
    let dy = clientY - (rect.top + rect.height / 2);
    const d = Math.hypot(dx, dy);
    if (d > R) { dx *= R / d; dy *= R / d; }
    knob.style.left = `calc(50% + ${dx}px)`; knob.style.top = `calc(50% + ${dy}px)`;
    onMove(dx / R, dy / R); // 归一化 -1..1
  }
  function reset() { knob.style.left = "50%"; knob.style.top = "50%"; onMove(0, 0); }
  function start(e) {
    if (!enabled) return;
    active = true; rect = stick.getBoundingClientRect(); stick.style.cursor = "grabbing";
    const t = e.touches ? e.touches[0] : e; pos(t.clientX, t.clientY); e.preventDefault();
  }
  function move(e) { if (!active) return; const t = e.touches ? e.touches[0] : e; pos(t.clientX, t.clientY); e.preventDefault(); }
  function end() { if (!active) return; active = false; stick.style.cursor = "grab"; reset(); }
  stick.addEventListener("mousedown", start); window.addEventListener("mousemove", move); window.addEventListener("mouseup", end);
  stick.addEventListener("touchstart", start); stick.addEventListener("touchmove", move); stick.addEventListener("touchend", end);
}
// 与 replica Studio 一致的手柄参数（pad_drive.py）
const MAX_V = 0.3;      // 满杆线速度 m/s
const MAX_W = 1.5;      // 满杆角速度 rad/s（replica 上限 3.0，取保守一半更稳）
const DEADZONE = 0.1;   // 摇杆死区，每轴单独算
// 死区处理：|v|<死区归零，否则保留（不重新缩放，与 replica 一致）
function dz(v) { return Math.abs(v) < DEADZONE ? 0 : v; }

function setupGamepad() {
  // 左摇杆：x→vy(左右横移), y→vx(前后，向上为前取负)。死区 + 缩放到 MAX_V
  setupStick("stick-l", "knob-l", (nx, ny) => {
    twist.vy = dz(-nx) * MAX_V; twist.vx = dz(-ny) * MAX_V; sendTwist();
  });
  // 右摇杆：x→vyaw(左转为正，向左为正取负)。死区 + 缩放到 MAX_W
  setupStick("stick-r", "knob-r", (nx, ny) => {
    twist.vyaw = dz(-nx) * MAX_W; sendTwist();
  });
  document.querySelectorAll(".dbtn").forEach((b) => b.onclick = () => log(`（按钮 ${b.dataset.btn} 暂未绑定功能）`));
}

// ── Custom Function（运行自训模型）────────────────────────
async function loadCustomOptions() {
  const sel = $("custom-select");
  try {
    const r = await fetch("/api/models"); const d = await r.json();
    const models = (d.ok && d.result) || [];
    sel.innerHTML = '<option value="">选择自定义模型…</option>' +
      models.map((m) => `<option value="${m.path}" data-name="${m.name}">${m.name}</option>`).join("");
  } catch { /* ignore */ }
}
function setupCustom() {
  $("btn-custom-run").onclick = async () => {
    const path = $("custom-select").value;
    if (!path) { log("请先选择一个自定义模型"); return; }
    const name = $("custom-select").selectedOptions[0].dataset.name;
    log(`运行自定义模型：${name}`);
    // 装入 walk 槽（底层细节，用户无感），再发相位驱动
    const r = await call("robot.loadPolicy", { slot: "walk", path });
    if (r === null) return;
    await drive({ action: "stop" });       // 停手柄 twist
    const d = await drive({ action: "phase", period: 4 });
    if (d.ok) { driveMode = "phase"; log("✓ 自定义动作运行中"); } pollState();
  };
  $("btn-custom-stop").onclick = async () => {
    await drive({ action: "stop" });
    // 切回官方走路模型，恢复手柄移动
    if (enabled) {
      await call("robot.loadPolicy", { slot: "walk", path: WALK_MODEL });
      await drive({ action: "twist" }); driveMode = "twist";
    }
    log("■ 自定义动作已停，已切回走路模型"); pollState();
  };
}

// ── 模型加载页 ────────────────────────────────────────────
async function loadModels() {
  await loadCustomOptions();
  const r = await fetch("/api/models"); const d = await r.json();
  const models = (d.ok && d.result) || [];
  const body = $("models-body");
  if (!models.length) { body.innerHTML = '<tr><td colspan="3" class="dim">暂无上传的模型</td></tr>'; return; }
  body.innerHTML = models.map((m) => `<tr>
    <td>${m.name}</td>
    <td class="dim">自定义动作</td>
    <td><button class="b-stop" onclick="window._useModel('${m.path}','${m.name}')">设为走路/动作</button></td>
  </tr>`).join("");
}
window._useModel = async (path, name) => {
  const r = await call("robot.loadPolicy", { slot: "walk", path });
  if (r !== null) log(`✓ 已选用模型：${name}`);
};
function setupUpload() {
  $("btn-upload").onclick = async () => {
    const f = $("upload-file").files[0];
    const name = ($("upload-name").value || (f && f.name.replace(/\.onnx$/, "")) || "model").trim();
    if (!f) { log("请先选择 .onnx 文件"); return; }
    log(`上传模型 ${name} …`);
    try {
      const r = await fetch("/api/upload", { method: "POST", headers: { "X-Model-Name": name }, body: f });
      const d = await r.json();
      if (d.ok) { log(`✓ 上传成功：${d.result.path}`); loadModels(); }
      else log(`✗ 上传失败：${d.error}`);
    } catch (e) { log(`✗ 上传失败：${e}`); }
  };
}

// ── 启动 ──────────────────────────────────────────────────
setupPrep(); setupGamepad(); setupCustom(); setupUpload();
route(); pollHealth(); pollState(); loadCustomOptions();
setInterval(pollHealth, 2000);
setInterval(pollState, 2000);
log("控制台已加载");
