// ============ YOLO 数据标注工具 - 前端逻辑 ============
// 坐标系: 标注框存储为 YOLO 归一化格式 [cls, cx, cy, w, h] (0-1)
// 画布变换: 屏幕坐标 = 图像像素坐标 * scale + offset

const State = {
  classes: [],          // ["insulator", "insulator_damage", ...]
  images: { train: [], val: [] },
  labeled: { train: new Set(), val: new Set() },
  datasetRoot: "",
  split: "train",
  currentName: null,
  currentImg: null,     // HTMLImageElement
  boxes: [],            // [[cls, cx, cy, w, h], ...]
  selectedCls: 0,
  selectedBox: -1,
  // 视图变换
  scale: 1,
  offsetX: 0,
  offsetY: 0,
  // 交互状态
  mode: "idle",         // idle | drawing | moving | resizing
  dragStart: null,
  drawBox: null,
  resizeHandle: null,
  dirty: false,
};

// 类别颜色调色板
const PALETTE = [
  "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
  "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
  "#dcbeff", "#9A6324", "#800000", "#aaffc3", "#808000",
  "#000075", "#a9a9a9",
];
function classColor(id) { return PALETTE[id % PALETTE.length]; }

// ============ API 封装 ============
async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  return res.json();
}
const getInfo = () => api("/api/info");
const getLabels = (split, name) => api(`/api/labels?split=${split}&name=${encodeURIComponent(name)}`);
const saveLabels = (split, name, boxes) => api("/api/labels", { method: "POST", body: JSON.stringify({ split, name, boxes }) });
const saveClasses = (classes) => api("/api/classes", { method: "POST", body: JSON.stringify({ classes }) });
const moveImage = (src, dst, name) => api("/api/move", { method: "POST", body: JSON.stringify({ src, dst, name }) });
const importImage = (url, split, name) => api("/api/import", { method: "POST", body: JSON.stringify({ url, split, name }) });
const deleteImage = (split, name) => api("/api/delete", { method: "POST", body: JSON.stringify({ split, name }) });
const browsePath = (p) => api(`/api/browse?path=${encodeURIComponent(p || "")}`);
const setDataset = (root) => api("/api/set_dataset", { method: "POST", body: JSON.stringify({ root }) });
const inspectModel = (model_path) => api("/api/inspect_model", { method: "POST", body: JSON.stringify({ model_path }) });
const autoAnnotate = (payload) => api("/api/auto_annotate", { method: "POST", body: JSON.stringify(payload) });

// ============ DOM 引用 ============
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const canvasWrap = $("canvasWrap");

// ============ Toast ============
let toastTimer = null;
function toast(msg, isError = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "toast show" + (isError ? " error" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.className = "toast", 2200);
}

// ============ 初始化 ============
async function init() {
  bindEvents();
  bindBrowserEvents();
  bindAutoEvents();
  await refreshInfo();
  selectSplit(State.split);
}

async function refreshInfo() {
  const info = await getInfo();
  applyInfo(info);
}

// 将后端 info 响应应用到 State 并刷新 UI（多处复用）
function applyInfo(info) {
  if (info.classes !== undefined) State.classes = info.classes || [];
  if (info.train !== undefined) State.images = { train: info.train || [], val: info.val || [] };
  syncLabeled(info);
  if (info.datasetRoot) {
    State.datasetRoot = info.datasetRoot;
    $("datasetRootLabel").textContent = info.datasetRoot;
    $("datasetRootLabel").title = info.datasetRoot;
  }
  renderImageList();
  renderClassList();
}

// 从后端响应同步 labeled 集合（trainLabeled/valLabeled）
function syncLabeled(info) {
  if (info.trainLabeled) State.labeled.train = new Set(info.trainLabeled);
  if (info.valLabeled) State.labeled.val = new Set(info.valLabeled);
}

// ============ 图片列表 ============
function renderImageList() {
  const list = $("imgList");
  const search = $("searchInput").value.toLowerCase();
  const imgs = State.images[State.split].filter(n => !search || n.toLowerCase().includes(search));
  $("imgCount").textContent = `${imgs.length} / ${State.images[State.split].length} 张图片`;
  list.innerHTML = "";
  imgs.forEach(name => {
    const li = document.createElement("li");
    li.textContent = name;
    if (name === State.currentName) li.classList.add("active");
    // 标记是否已标注
    const labeled = State.labeled[State.split].has(name);
    // 当前正在编辑的图片以实时状态为准（未保存的标注也算已标注）
    const isCurrent = name === State.currentName;
    const effectivelyLabeled = isCurrent ? State.boxes.length > 0 : labeled;
    li.classList.add(effectivelyLabeled ? "has-label" : "no-label");
    li.title = effectivelyLabeled ? "已标注" : "未标注";
    li.onclick = () => loadImage(name);
    list.appendChild(li);
  });
}

// 仅更新当前图片对应列表项的标注状态（不重建列表，保留滚动）
function updateCurrentListItemStatus() {
  if (!State.currentName) return;
  const items = $("imgList").children;
  const labeled = State.boxes.length > 0;
  for (const li of items) {
    if (li.textContent === State.currentName) {
      li.classList.toggle("has-label", labeled);
      li.classList.toggle("no-label", !labeled);
      li.title = labeled ? "已标注" : "未标注";
      break;
    }
  }
}

function selectSplit(split) {
  // 切换 split 前若有改动先保存
  if (State.dirty) { saveCurrent(); }
  State.split = split;
  $("splitSelect").value = split;
  State.currentName = null;
  State.boxes = [];
  State.currentImg = null;
  clearCanvas();
  renderImageList();
  renderAnnoList();
  updateStatus();
  // 自动选第一张
  const imgs = State.images[split];
  if (imgs.length) loadImage(imgs[0]);
}

async function loadImage(name) {
  if (State.dirty) await saveCurrent();
  State.currentName = name;
  State.boxes = [];
  State.selectedBox = -1;
  State.mode = "idle";
  // 读取标签
  try {
    const data = await getLabels(State.split, name);
    State.boxes = data.boxes || [];
  } catch (e) {}
  // 加载图片
  const img = new Image();
  img.onload = () => {
    State.currentImg = img;
    fitToScreen();
    render();
    renderAnnoList();
    updateStatus();
    renderImageList();
  };
  img.onerror = () => toast("图片加载失败", true);
  img.src = `/api/image?split=${State.split}&name=${encodeURIComponent(name)}&t=${Date.now()}`;
}

// ============ 画布变换 ============
function fitToScreen() {
  const img = State.currentImg;
  if (!img) return;
  const cw = canvasWrap.clientWidth - 20;
  const ch = canvasWrap.clientHeight - 20;
  canvas.width = cw;
  canvas.height = ch;
  const sx = cw / img.naturalWidth;
  const sy = ch / img.naturalHeight;
  State.scale = Math.min(sx, sy, 1);
  State.offsetX = (cw - img.naturalWidth * State.scale) / 2;
  State.offsetY = (ch - img.naturalHeight * State.scale) / 2;
}

function clearCanvas() {
  canvas.width = canvasWrap.clientWidth - 20;
  canvas.height = canvasWrap.clientHeight - 20;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

// 屏幕坐标 -> 图像归一化坐标
function screenToNorm(sx, sy) {
  const img = State.currentImg;
  if (!img) return null;
  const px = (sx - State.offsetX) / State.scale;
  const py = (sy - State.offsetY) / State.scale;
  return { x: px / img.naturalWidth, y: py / img.naturalHeight };
}
// 归一化坐标 -> 屏幕坐标
function normToScreen(nx, ny) {
  const img = State.currentImg;
  if (!img) return null;
  const px = nx * img.naturalWidth;
  const py = ny * img.naturalHeight;
  return { x: px * State.scale + State.offsetX, y: py * State.scale + State.offsetY };
}

function clamp01(v) { return Math.max(0, Math.min(1, v)); }

// 将标注框整体限制在图片边界 [0,1] 内：先压缩尺寸上限，再平移避免越界
function clampBox(box) {
  let [cls, cx, cy, w, h] = box;
  // 尺寸不能超过整图
  w = Math.min(w, 1);
  h = Math.min(h, 1);
  let left = cx - w / 2, right = cx + w / 2;
  let top = cy - h / 2, bottom = cy + h / 2;
  // 平移使边缘回到边界内（宽度<=1时左右只会触发其一）
  if (left < 0) { right -= left; left = 0; }
  if (right > 1) { left -= (right - 1); right = 1; }
  if (top < 0) { bottom -= top; top = 0; }
  if (bottom > 1) { top -= (bottom - 1); bottom = 1; }
  // 兜底：尺寸大于1时两边都被裁
  left = clamp01(left); right = clamp01(right);
  top = clamp01(top); bottom = clamp01(bottom);
  return [cls, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top];
}

// ============ 渲染 ============
function render() {
  if (!State.currentImg) { clearCanvas(); return; }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // 画图片
  ctx.drawImage(State.currentImg, State.offsetX, State.offsetY,
    State.currentImg.naturalWidth * State.scale,
    State.currentImg.naturalHeight * State.scale);

  // 画标注框
  State.boxes.forEach((b, i) => drawBox(b, i === State.selectedBox));
  // 画正在绘制的框
  if (State.drawBox) drawBox(State.drawBox, false, true);
  updateStatus();
}

function drawBox(box, selected, drawing) {
  const [cls, cx, cy, w, h] = box;
  const tl = normToScreen(cx - w / 2, cy - h / 2);
  const br = normToScreen(cx + w / 2, cy + h / 2);
  if (!tl || !br) return;
  const color = classColor(cls);
  ctx.lineWidth = 2;
  ctx.strokeStyle = color;
  ctx.strokeRect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
  // 半透明填充
  ctx.fillStyle = color + "22";
  ctx.fillRect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
  // 标签
  const label = `${cls}:${State.classes[cls] || "?"}`;
  ctx.font = "12px sans-serif";
  const tw = ctx.measureText(label).width;
  ctx.fillStyle = color;
  ctx.fillRect(tl.x, tl.y - 16, tw + 8, 16);
  ctx.fillStyle = "#fff";
  ctx.fillText(label, tl.x + 4, tl.y - 4);
  // 选中态: 画调整手柄
  if (selected && !drawing) {
    const handles = getHandles(box);
    ctx.fillStyle = "#fff";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    handles.forEach(h => {
      ctx.fillRect(h.x - 4, h.y - 4, 8, 8);
      ctx.strokeRect(h.x - 4, h.y - 4, 8, 8);
    });
  }
}

function getHandles(box) {
  const [cls, cx, cy, w, h] = box;
  const c = normToScreen(cx, cy);
  const tl = normToScreen(cx - w / 2, cy - h / 2);
  const tr = normToScreen(cx + w / 2, cy - h / 2);
  const bl = normToScreen(cx - w / 2, cy + h / 2);
  const br = normToScreen(cx + w / 2, cy + h / 2);
  return [
    { name: "tl", x: tl.x, y: tl.y },
    { name: "tr", x: tr.x, y: tr.y },
    { name: "bl", x: bl.x, y: bl.y },
    { name: "br", x: br.x, y: br.y },
    { name: "c", x: c.x, y: c.y },
  ];
}

function hitTestBox(sx, sy) {
  // 从上往下（后绘制的优先）
  for (let i = State.boxes.length - 1; i >= 0; i--) {
    const b = State.boxes[i];
    const [cls, cx, cy, w, h] = b;
    const tl = normToScreen(cx - w / 2, cy - h / 2);
    const br = normToScreen(cx + w / 2, cy + h / 2);
    if (sx >= tl.x - 4 && sx <= br.x + 4 && sy >= tl.y - 4 && sy <= br.y + 4) {
      return i;
    }
  }
  return -1;
}

// 仅当鼠标靠近框的边框或中心点时才返回该框索引（用于触发移动），
// 点在框内部但远离边框/中心 → 返回 -1（交给绘制新框逻辑）
const BORDER_HIT = 8;   // 边框吸附阈值(像素)
const CENTER_HIT = 12;  // 中心点吸附阈值(像素)
function hitTestBorderOrCenter(sx, sy) {
  for (let i = State.boxes.length - 1; i >= 0; i--) {
    const [cls, cx, cy, w, h] = State.boxes[i];
    const tl = normToScreen(cx - w / 2, cy - h / 2);
    const br = normToScreen(cx + w / 2, cy + h / 2);
    const center = normToScreen(cx, cy);
    // 靠近中心点
    if (Math.hypot(sx - center.x, sy - center.y) < CENTER_HIT) return i;
    // 必须在框内（含小幅外扩）才判断边框
    const inside = sx >= tl.x - BORDER_HIT && sx <= br.x + BORDER_HIT
                && sy >= tl.y - BORDER_HIT && sy <= br.y + BORDER_HIT;
    if (!inside) continue;
    const dLeft = Math.abs(sx - tl.x), dRight = Math.abs(sx - br.x);
    const dTop = Math.abs(sy - tl.y), dBottom = Math.abs(sy - br.y);
    if (Math.min(dLeft, dRight, dTop, dBottom) < BORDER_HIT) return i;
  }
  return -1;
}

function hitTestHandle(sx, sy) {
  if (State.selectedBox < 0) return null;
  const box = State.boxes[State.selectedBox];
  const handles = getHandles(box);
  for (const h of handles) {
    if (Math.abs(sx - h.x) < 6 && Math.abs(sy - h.y) < 6) return h;
  }
  return null;
}

// ============ 鼠标交互 ============
function getMousePos(e) {
  const rect = canvas.getBoundingClientRect();
  return { x: e.clientX - rect.left, y: e.clientY - rect.top };
}

canvas.addEventListener("mousedown", (e) => {
  if (!State.currentImg) return;
  const m = getMousePos(e);

  if (e.button === 2) {
    // 右键: 删除点击的框
    const idx = hitTestBox(m.x, m.y);
    if (idx >= 0) {
      State.boxes.splice(idx, 1);
      State.selectedBox = -1;
      State.dirty = true;
      render();
      renderAnnoList();
    }
    return;
  }

  if (e.button === 1 || e.shiftKey) {
    // 中键或Shift: 平移
    State.mode = "panning";
    State.dragStart = { x: m.x, y: m.y, ox: State.offsetX, oy: State.offsetY };
    canvas.classList.add("panning");
    return;
  }

  // 左键
  // 1. 检查是否点中选中框的手柄(四角/中心)
  const handle = hitTestHandle(m.x, m.y);
  if (handle) {
    State.mode = "resizing";
    State.resizeHandle = handle.name;
    State.dragStart = { x: m.x, y: m.y, box: [...State.boxes[State.selectedBox]] };
    return;
  }
  // 2. 仅当靠近某框的边框或中心点时才触发移动，否则进入绘制新框
  const idx = hitTestBorderOrCenter(m.x, m.y);
  if (idx >= 0) {
    State.selectedBox = idx;
    State.mode = "moving";
    State.dragStart = { x: m.x, y: m.y, box: [...State.boxes[idx]] };
    render();
    renderAnnoList();
    return;
  }
  // 3. 开始绘制新框
  State.selectedBox = -1;
  State.mode = "drawing";
  const n = screenToNorm(m.x, m.y);
  State.dragStart = { x: m.x, y: m.y };
  State.drawBox = [State.selectedCls, n.x, n.y, 0, 0];
  render();
  renderAnnoList();
});

canvas.addEventListener("mousemove", (e) => {
  if (!State.currentImg) return;
  const m = getMousePos(e);

  if (State.mode === "panning") {
    State.offsetX = State.dragStart.ox + (m.x - State.dragStart.x);
    State.offsetY = State.dragStart.oy + (m.y - State.dragStart.y);
    render();
    return;
  }

  if (State.mode === "drawing" && State.drawBox) {
    const s = screenToNorm(m.x, m.y);
    const start = screenToNorm(State.dragStart.x, State.dragStart.y);
    const x1 = Math.min(start.x, s.x), x2 = Math.max(start.x, s.x);
    const y1 = Math.min(start.y, s.y), y2 = Math.max(start.y, s.y);
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, w = x2 - x1, h = y2 - y1;
    const clamped = clampBox([State.drawBox[0], cx, cy, w, h]);
    State.drawBox[1] = clamped[1];
    State.drawBox[2] = clamped[2];
    State.drawBox[3] = clamped[3];
    State.drawBox[4] = clamped[4];
    render();
    return;
  }

  if (State.mode === "moving" && State.selectedBox >= 0) {
    const n = screenToNorm(m.x, m.y);
    const startN = screenToNorm(State.dragStart.x, State.dragStart.y);
    const orig = State.dragStart.box;
    const dx = n.x - startN.x, dy = n.y - startN.y;
    State.boxes[State.selectedBox] = clampBox([orig[0], orig[1] + dx, orig[2] + dy, orig[3], orig[4]]);
    render();
    renderAnnoList();
    return;
  }

  if (State.mode === "resizing" && State.selectedBox >= 0) {
    const orig = State.dragStart.box;
    const [ocx, ocy, ow, oh] = [orig[1], orig[2], orig[3], orig[4]];
    const n = screenToNorm(m.x, m.y);
    let ncx = ocx, ncy = ocy, nw = ow, nh = oh;
    const halfW = ow / 2, halfH = oh / 2;
    const left = ocx - halfW, right = ocx + halfW, top = ocy - halfH, bottom = ocy + halfH;
    switch (State.resizeHandle) {
      case "tl": nw = right - n.x; nh = bottom - n.y; ncx = (n.x + right) / 2; ncy = (n.y + bottom) / 2; break;
      case "tr": nw = n.x - left; nh = bottom - n.y; ncx = (n.x + left) / 2; ncy = (n.y + bottom) / 2; break;
      case "bl": nw = right - n.x; nh = n.y - top; ncx = (n.x + right) / 2; ncy = (n.y + top) / 2; break;
      case "br": nw = n.x - left; nh = n.y - top; ncx = (n.x + left) / 2; ncy = (n.y + top) / 2; break;
      case "c": ncx = n.x; ncy = n.y; break;
    }
    if (nw < 0.002) nw = 0.002;
    if (nh < 0.002) nh = 0.002;
    State.boxes[State.selectedBox] = clampBox([orig[0], ncx, ncy, nw, nh]);
    render();
    renderAnnoList();
    return;
  }

  // hover: 改变光标
  const handle = hitTestHandle(m.x, m.y);
  if (handle) {
    canvas.style.cursor = handle.name === "c" ? "move" : "nwse-resize";
  } else if (hitTestBorderOrCenter(m.x, m.y) >= 0) {
    canvas.style.cursor = "move";
  } else {
    canvas.style.cursor = "crosshair";
  }
});

window.addEventListener("mouseup", (e) => {
  if (State.mode === "drawing" && State.drawBox) {
    // 太小的框忽略
    if (State.drawBox[3] > 0.005 && State.drawBox[4] > 0.005) {
      State.boxes.push(State.drawBox);
      State.selectedBox = State.boxes.length - 1;
      State.dirty = true;
    }
    State.drawBox = null;
    render();
    renderAnnoList();
    updateCurrentListItemStatus();
  } else if (State.mode === "moving" || State.mode === "resizing") {
    State.dirty = true;
    updateCurrentListItemStatus();
  }
  State.mode = "idle";
  State.resizeHandle = null;
  canvas.classList.remove("panning");
});

// 滚轮缩放
canvas.addEventListener("wheel", (e) => {
  if (!State.currentImg) return;
  e.preventDefault();
  const m = getMousePos(e);
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  const newScale = Math.max(0.05, Math.min(20, State.scale * factor));
  // 以鼠标为中心缩放
  const imgX = (m.x - State.offsetX) / State.scale;
  const imgY = (m.y - State.offsetY) / State.scale;
  State.scale = newScale;
  State.offsetX = m.x - imgX * newScale;
  State.offsetY = m.y - imgY * newScale;
  render();
}, { passive: false });

// 禁用右键菜单
canvas.addEventListener("contextmenu", (e) => e.preventDefault());

// ============ 状态栏 ============
function updateStatus() {
  $("fileNameLabel").textContent = State.currentName || "未选择图片";
  $("zoomLabel").textContent = `缩放: ${(State.scale * 100).toFixed(0)}%`;
  if (State.currentImg) {
    $("imgSizeLabel").textContent = `${State.currentImg.naturalWidth}×${State.currentImg.naturalHeight}`;
  } else {
    $("imgSizeLabel").textContent = "";
  }
  $("boxCountLabel").textContent = `${State.boxes.length} 个标注`;
}

// ============ 类别面板 ============
function renderClassList() {
  const el = $("classList");
  el.innerHTML = "";
  State.classes.forEach((name, id) => {
    const div = document.createElement("div");
    div.className = "class-item" + (id === State.selectedCls ? " active" : "");
    div.innerHTML = `<span class="class-color" style="background:${classColor(id)}"></span>
      <span class="class-id">${id}</span><span>${name}</span>`;
    div.onclick = () => { State.selectedCls = id; renderClassList(); };
    el.appendChild(div);
  });
  if (State.classes.length === 0) {
    el.innerHTML = '<div style="color:#888;font-size:12px">暂无类别，点击「类别」添加</div>';
  }
}

// ============ 标注列表 ============
function renderAnnoList() {
  const el = $("annoList");
  $("annoCount").textContent = State.boxes.length;
  el.innerHTML = "";
  State.boxes.forEach((b, i) => {
    const li = document.createElement("li");
    if (i === State.selectedBox) li.classList.add("selected");
    const [cls, cx, cy, w, h] = b;
    const options = State.classes.map((name, id) =>
      `<option value="${id}" ${id === cls ? "selected" : ""}>${id}: ${name}</option>`
    ).join("");
    li.innerHTML = `<span class="class-color" style="background:${classColor(cls)}"></span>
      <select class="anno-cls" title="修改类别">${options}</select>
      <span style="color:#888;font-size:11px">${(w*100).toFixed(1)}×${(h*100).toFixed(1)}</span>
      <span class="del-anno" title="删除">✕</span>`;
    // 类别下拉变更
    const sel = li.querySelector(".anno-cls");
    sel.onchange = () => {
      State.boxes[i][0] = parseInt(sel.value);
      State.selectedCls = State.boxes[i][0];
      State.selectedBox = i;
      State.dirty = true;
      render(); renderAnnoList(); renderClassList();
    };
    li.onclick = (e) => {
      if (e.target.classList.contains("del-anno")) {
        State.boxes.splice(i, 1);
        if (State.selectedBox === i) State.selectedBox = -1;
        State.dirty = true;
        render(); renderAnnoList();
        updateCurrentListItemStatus();
        return;
      }
      // 点击下拉框自身不触发选中（交给原生下拉）
      if (e.target.tagName === "SELECT" || e.target.tagName === "OPTION") return;
      State.selectedBox = i;
      State.selectedCls = cls;
      render(); renderAnnoList(); renderClassList();
    };
    el.appendChild(li);
  });
}

// ============ 保存 ============
async function saveCurrent() {
  if (!State.currentName) return;
  try {
    await saveLabels(State.split, State.currentName, State.boxes);
    State.dirty = false;
    // 更新当前图片的标注状态并刷新列表
    const set = State.labeled[State.split];
    if (State.boxes.length > 0) set.add(State.currentName);
    else set.delete(State.currentName);
    renderImageList();
    toast("已保存");
  } catch (e) {
    toast("保存失败", true);
  }
}

// ============ 翻页 ============
function gotoImage(offset) {
  const imgs = State.images[State.split];
  if (!imgs.length) return;
  let idx = imgs.indexOf(State.currentName);
  if (idx < 0) idx = 0;
  idx = (idx + offset + imgs.length) % imgs.length;
  loadImage(imgs[idx]);
}

// ============ 移动到另一 split ============
async function moveTo(dst) {
  if (!State.currentName) return;
  if (State.dirty) await saveCurrent();
  const res = await moveImage(State.split, dst, State.currentName);
  if (res.ok) {
    State.images = { train: res.train, val: res.val };
    syncLabeled(res);
    State.split = dst;
    $("splitSelect").value = dst;
    toast(`已移动到 ${dst}`);
    renderImageList();
    // 加载新 split 第一张或原同名图
    if (State.images[dst].includes(State.currentName)) {
      loadImage(State.currentName);
    } else if (State.images[dst].length) {
      loadImage(State.images[dst][0]);
    } else {
      State.currentName = null; State.currentImg = null; clearCanvas();
    }
  } else {
    toast(res.msg || "移动失败", true);
  }
}

// ============ 删除图片 ============
async function removeImage() {
  if (!State.currentName) return;
  if (!confirm(`确定删除 ${State.currentName} 及其标注吗？`)) return;
  const res = await deleteImage(State.split, State.currentName);
  State.images = { train: res.train, val: res.val };
  syncLabeled(res);
  toast("已删除");
  State.currentName = null; State.currentImg = null; State.boxes = [];
  clearCanvas(); renderImageList(); renderAnnoList(); updateStatus();
  if (State.images[State.split].length) loadImage(State.images[State.split][0]);
}

// ============ 类别管理弹窗 ============
function openClassModal() {
  renderManageClassList();
  $("classModal").classList.add("show");
}
function renderManageClassList() {
  const el = $("manageClassList");
  el.innerHTML = "";
  State.classes.forEach((name, id) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="class-color" style="background:${classColor(id)}"></span>
      <span class="id-tag">${id}</span>
      <input class="name" value="${name}" data-id="${id}">
      <button class="del-class" data-id="${id}">删除</button>`;
    el.appendChild(li);
  });
  el.querySelectorAll(".del-class").forEach(b => {
    b.onclick = () => {
      const id = parseInt(b.dataset.id);
      State.classes.splice(id, 1);
      // 重排已有标注的 cls id
      State.boxes.forEach(box => {
        if (box[0] > id) box[0]--;
        else if (box[0] === id) box[0] = 0;
      });
      if (State.selectedCls >= State.classes.length) State.selectedCls = 0;
      renderManageClassList();
    };
  });
}

// ============ 导入图片弹窗 ============
function openImportModal() {
  $("importUrl").value = "";
  $("importName").value = "";
  $("importSplit").value = State.split;
  $("importModal").classList.add("show");
}
async function doImport() {
  const url = $("importUrl").value.trim();
  const split = $("importSplit").value;
  let name = $("importName").value.trim();
  if (!url) return toast("请输入 URL", true);
  toast("下载中...");
  const res = await importImage(url, split, name);
  if (res.ok) {
    State.images = { train: res.train, val: res.val };
    syncLabeled(res);
    $("importModal").classList.remove("show");
    toast(`已导入: ${res.name}`);
    renderImageList();
    State.split = split;
    $("splitSelect").value = split;
    loadImage(res.name || name);
  } else {
    toast(res.msg || "导入失败", true);
  }
}

// ============ 事件绑定 ============
function bindEvents() {
  $("splitSelect").onchange = (e) => selectSplit(e.target.value);
  $("prevBtn").onclick = () => gotoImage(-1);
  $("nextBtn").onclick = () => gotoImage(1);
  $("saveBtn").onclick = saveCurrent;
  $("moveToValBtn").onclick = () => moveTo("val");
  $("moveToTrainBtn").onclick = () => moveTo("train");
  $("deleteImgBtn").onclick = removeImage;
  $("manageClassBtn").onclick = openClassModal;
  $("importBtn").onclick = openImportModal;
  $("pickDatasetBtn").onclick = () => openBrowser("dataset", "选择数据集根目录", true);
  $("datasetRootLabel").onclick = () => openBrowser("dataset", "选择数据集根目录", true);
  $("autoAnnotateBtn").onclick = openAutoModal;

  $("searchInput").oninput = renderImageList;

  // 弹窗关闭
  document.querySelectorAll("[data-close]").forEach(b => {
    b.onclick = () => b.closest(".modal").classList.remove("show");
  });
  document.querySelectorAll(".modal").forEach(m => {
    m.onclick = (e) => { if (e.target === m) m.classList.remove("show"); };
  });

  // 类别管理
  $("addClassBtn").onclick = () => {
    const name = $("newClassName").value.trim();
    if (!name) return;
    State.classes.push(name);
    $("newClassName").value = "";
    renderManageClassList();
  };
  $("newClassName").onkeydown = (e) => { if (e.key === "Enter") $("addClassBtn").click(); };
  $("saveClassBtn").onclick = async () => {
    // 收集名字
    const inputs = $("manageClassList").querySelectorAll("input.name");
    inputs.forEach(inp => {
      const id = parseInt(inp.dataset.id);
      State.classes[id] = inp.value.trim() || `class_${id}`;
    });
    await saveClasses(State.classes);
    $("classModal").classList.remove("show");
    renderClassList(); render();
    toast("类别已保存");
  };

  // 导入
  $("doImportBtn").onclick = doImport;

  // 键盘快捷键
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
    // 任何弹窗打开时不响应画布快捷键
    if (document.querySelector(".modal.show")) return;
    if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") { e.preventDefault(); gotoImage(-1); }
    else if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") { e.preventDefault(); gotoImage(1); }
    else if (e.key === "s" || e.key === "S") { e.preventDefault(); saveCurrent(); }
    else if (e.key === "Escape") {
      State.drawBox = null; State.mode = "idle"; State.selectedBox = -1;
      render(); renderAnnoList();
    }
    else if (e.key === "Delete") {
      if (State.selectedBox >= 0) {
        State.boxes.splice(State.selectedBox, 1);
        State.selectedBox = -1; State.dirty = true;
        render(); renderAnnoList();
        updateCurrentListItemStatus();
      }
    }
    else if (/^[1-9]$/.test(e.key)) {
      const id = parseInt(e.key) - 1;
      if (id < State.classes.length) { State.selectedCls = id; renderClassList(); }
    }
  });

  // 窗口大小变化
  window.addEventListener("resize", () => {
    if (State.currentImg) { fitToScreen(); render(); }
  });
}

// ============ 文件浏览器（通用） ============
const Browser = {
  mode: "",       // "dataset" | "model"
  pickDir: true,  // true=只确认目录, false=可选文件
  currentPath: "",
  selectedPath: "",
  onConfirm: null,
};

async function openBrowser(mode, title, pickDir) {
  Browser.mode = mode;
  Browser.pickDir = !!pickDir;
  Browser.selectedPath = "";
  Browser.onConfirm = null;
  $("browserTitle").textContent = title;
  // 初始路径：数据集根目录 或 上次位置
  let start = State.datasetRoot || "";
  if (!start) {
    try {
      const drives = await browsePath("");
      if (drives.is_drive_list && drives.items.length) start = drives.items[0];
    } catch (e) {}
  }
  await loadBrowser(start);
  $("browserModal").classList.add("show");
}

async function loadBrowser(p) {
  try {
    const data = await browsePath(p);
    if (data.is_drive_list) {
      Browser.currentPath = "";
      $("browserPathInput").value = "";
      renderDriveList(data.items);
    } else {
      Browser.currentPath = data.path;
      $("browserPathInput").value = data.path;
      renderBrowserList(data.items, data.parent);
    }
    updateBrowserSelected();
  } catch (e) {
    toast("无法读取目录", true);
  }
}

function renderDriveList(drives) {
  const list = $("browserList");
  list.innerHTML = "";
  drives.forEach(d => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="icon dir">💾</span><span class="name">${d}</span>`;
    li.onclick = () => loadBrowser(d);
    list.appendChild(li);
  });
}

function renderBrowserList(items, parent) {
  const list = $("browserList");
  list.innerHTML = "";
  if (parent) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="icon dir">⬆</span><span class="name">.. (上级)</span>`;
    li.onclick = () => loadBrowser(parent);
    list.appendChild(li);
  }
  items.forEach(it => {
    const li = document.createElement("li");
    li.dataset.path = it.path;
    const icon = it.is_dir ? "📁" : (it.is_pt ? "🧠" : "📄");
    const cls = it.is_dir ? "dir" : (it.is_pt ? "pt" : "");
    li.innerHTML = `<span class="icon ${cls}">${icon}</span><span class="name">${it.name}</span>`;
    li.onclick = () => {
      if (it.is_dir) {
        loadBrowser(it.path);
      } else {
        // 选中文件
        Browser.selectedPath = it.path;
        document.querySelectorAll("#browserList li").forEach(x => x.classList.remove("selected"));
        li.classList.add("selected");
        updateBrowserSelected();
      }
    };
    li.ondblclick = () => { if (it.is_dir) loadBrowser(it.path); };
    list.appendChild(li);
  });
}

function updateBrowserSelected() {
  const el = $("browserSelected");
  // 目录模式下，当前路径即为选中
  if (Browser.pickDir) {
    el.textContent = Browser.currentPath || "未选择";
    Browser.selectedPath = Browser.currentPath;
    $("browserConfirmBtn").disabled = !Browser.currentPath;
  } else {
    el.textContent = Browser.selectedPath || "未选择";
    $("browserConfirmBtn").disabled = !Browser.selectedPath;
  }
}

// 文件浏览器事件
function bindBrowserEvents() {
  $("browserGoBtn").onclick = () => loadBrowser($("browserPathInput").value.trim());
  $("browserPathInput").onkeydown = (e) => { if (e.key === "Enter") loadBrowser(e.target.value.trim()); };
  $("browserUpBtn").onclick = async () => {
    const data = await browsePath(Browser.currentPath);
    if (data.parent) loadBrowser(data.parent);
  };
  $("browserCancelBtn").onclick = () => $("browserModal").classList.remove("show");
  $("browserConfirmBtn").onclick = async () => {
    const sel = Browser.pickDir ? Browser.currentPath : Browser.selectedPath;
    if (!sel) return;
    if (Browser.onConfirm) {
      const cb = Browser.onConfirm;
      Browser.onConfirm = null;
      $("browserModal").classList.remove("show");
      cb(sel);
      return;
    }
    if (Browser.mode === "dataset") {
      toast("切换数据集...");
      const res = await setDataset(sel);
      if (res.ok) {
        applyInfo(res);
        State.currentName = null;
        State.currentImg = null;
        State.boxes = [];
        clearCanvas();
        toast("已切换数据集");
        // 加载第一张
        if (State.images[State.split].length) loadImage(State.images[State.split][0]);
      } else {
        toast(res.error || "切换失败", true);
      }
      $("browserModal").classList.remove("show");
    } else if (Browser.mode === "model") {
      $("autoModelPath").value = sel;
      $("browserModal").classList.remove("show");
    }
  };
}

// ============ 自动标注弹窗 ============
const AutoState = {
  modelNames: {},      // {modelCls: name}
  idMapping: {},       // {modelCls: datasetCls}
  results: null,       // {name: [[cls,cx,cy,w,h], ...]}
  confidences: {},     // {name: [conf,...]}
  applied: new Set(),
};

function openAutoModal() {
  $("autoModelPath").value = "";
  $("autoSplit").value = State.split;
  $("autoScope").value = "unlabeled";
  AutoState.modelNames = {};
  AutoState.idMapping = {};
  AutoState.results = null;
  AutoState.confidences = {};
  AutoState.applied = new Set();
  renderIdMapping();
  renderAutoResults();
  $("autoApplyBtn").disabled = true;
  $("autoApplyAllBtn").disabled = true;
  $("autoModal").classList.add("show");
}

function pickModel() {
  openBrowser("model", "选择 .pt 模型文件", false);
  Browser.onConfirm = (p) => { $("autoModelPath").value = p; };
}

async function doInspect() {
  const mp = $("autoModelPath").value.trim();
  if (!mp) return toast("请先选择模型文件", true);
  toast("读取模型类别...");
  const res = await inspectModel(mp);
  if (res.ok) {
    AutoState.modelNames = res.names || {};
    // 默认映射：按 id 顺序对应，超出则映射到 0
    const dsCount = State.classes.length;
    AutoState.idMapping = {};
    Object.keys(AutoState.modelNames).forEach(k => {
      const id = parseInt(k);
      AutoState.idMapping[k] = id < dsCount ? id : 0;
    });
    renderIdMapping();
    toast(`读取到 ${Object.keys(AutoState.modelNames).length} 个类别`);
  } else {
    toast(res.error || "读取失败", true);
  }
}

function renderIdMapping() {
  const el = $("idMappingList");
  el.innerHTML = "";
  const keys = Object.keys(AutoState.modelNames);
  if (!keys.length) {
    el.innerHTML = '<div class="empty-hint">先选择模型并点击「读取类别」</div>';
    return;
  }
  // 数据集类别下拉选项
  const dsOptions = State.classes.map((n, i) => `<option value="${i}">${i}: ${n}</option>`).join("");
  keys.sort((a, b) => parseInt(a) - parseInt(b));
  keys.forEach(k => {
    const row = document.createElement("div");
    row.className = "id-mapping-row";
    const cur = AutoState.idMapping[k] !== undefined ? AutoState.idMapping[k] : 0;
    row.innerHTML = `<span class="model-cls">模型 ${k}: ${AutoState.modelNames[k]}</span>
      <span class="arrow">→</span>
      <select data-model-cls="${k}">${dsOptions}</select>`;
    const sel = row.querySelector("select");
    sel.value = cur;
    sel.onchange = () => { AutoState.idMapping[k] = parseInt(sel.value); };
    el.appendChild(row);
  });
}

async function doAutoRun() {
  const mp = $("autoModelPath").value.trim();
  if (!mp) return toast("请先选择模型文件", true);
  if (!Object.keys(AutoState.modelNames).length) {
    if (!confirm("尚未读取模型类别，将使用默认 id 映射（相同 id 直接对应）。继续？")) return;
    // 默认映射
    const dsCount = State.classes.length;
    AutoState.idMapping = {};
    // 不知道模型有多少类，先空着，后端未配置映射时保持原 id
  }
  const split = $("autoSplit").value;
  const scope = $("autoScope").value;
  // 决定要预测哪些图片
  let names = [];
  if (scope === "current") {
    if (!State.currentName) return toast("当前无图片", true);
    names = [State.currentName];
  } else if (scope === "unlabeled") {
    names = State.images[split].filter(n => !State.labeled[split].has(n));
    // 当前正在编辑的也算
    names = names.filter(n => n !== State.currentName);
    if (State.currentName && State.split === split && State.boxes.length === 0) {
      // 已包含
    }
    if (!names.length) return toast("没有未标注的图片", true);
  } else {
    names = State.images[split];
    if (!names.length) return toast("该 split 无图片", true);
  }
  // 把 idMapping 的 key 转字符串
  const mapping = {};
  Object.keys(AutoState.idMapping).forEach(k => { mapping[k] = AutoState.idMapping[k]; });
  const payload = {
    model_path: mp,
    split,
    names,
    conf: parseFloat($("autoConf").value) || 0.25,
    iou: parseFloat($("autoIou").value) || 0.45,
    imgsz: parseInt($("autoImgsz").value) || 640,
    id_mapping: mapping,
  };
  $("autoRunBtn").disabled = true;
  $("autoRunBtn").textContent = "推理中...";
  toast(`推理中（${names.length} 张）...`);
  try {
    const res = await autoAnnotate(payload);
    if (res.ok) {
      AutoState.results = res.results || {};
      AutoState.confidences = res.confidences || {};
      AutoState.applied = new Set();
      renderAutoResults();
      $("autoApplyBtn").disabled = false;
      $("autoApplyAllBtn").disabled = false;
      const total = Object.values(AutoState.results).reduce((s, b) => s + b.length, 0);
      toast(`完成: ${Object.keys(AutoState.results).length} 张 / ${total} 个框`);
    } else {
      toast(res.error || "推理失败", true);
    }
  } catch (e) {
    toast("推理请求失败: " + e.message, true);
  } finally {
    $("autoRunBtn").disabled = false;
    $("autoRunBtn").textContent = "开始推理";
  }
}

function renderAutoResults() {
  const el = $("autoResults");
  const hint = $("autoPreviewHint");
  el.innerHTML = "";
  if (!AutoState.results) {
    hint.textContent = "";
    return;
  }
  const names = Object.keys(AutoState.results);
  const totalBoxes = names.reduce((s, n) => s + AutoState.results[n].length, 0);
  const applied = names.filter(n => AutoState.applied.has(n)).length;
  hint.textContent = `${names.length} 张 / ${totalBoxes} 个框，已应用 ${applied} 张`;
  names.forEach(n => {
    const boxes = AutoState.results[n];
    const confs = AutoState.confidences[n] || [];
    const li = document.createElement("div");
    li.className = "auto-result-item" + (AutoState.applied.has(n) ? " applied" : "");
    const avgConf = confs.length ? (confs.reduce((s, c) => s + c, 0) / confs.length).toFixed(2) : "-";
    li.innerHTML = `<span class="fn">${n}</span>
      <span class="count">${boxes.length} 框</span>
      <span style="color:#888;font-size:11px">avg ${avgConf}</span>
      <span class="apply-one" title="应用到该图并跳转">应用</span>`;
    li.querySelector(".apply-one").onclick = () => applyOne(n);
    el.appendChild(li);
  });
}

async function applyOne(name) {
  if (!AutoState.results || !AutoState.results[name]) return;
  const split = $("autoSplit").value;
  const overwrite = $("autoOverwrite").checked;
  // 若 split 与当前不同，先切换
  if (State.split !== split) {
    State.split = split;
    $("splitSelect").value = split;
  }
  // 加载该图（会读取已有标注）
  await loadImage(name);
  const newBoxes = AutoState.results[name];
  if (overwrite) {
    State.boxes = newBoxes.map(b => [...b]);
  } else {
    State.boxes = [...State.boxes, ...newBoxes.map(b => [...b])];
  }
  State.selectedBox = -1;
  State.dirty = true;
  render();
  renderAnnoList();
  updateCurrentListItemStatus();
  AutoState.applied.add(name);
  renderAutoResults();
  toast(`已应用到 ${name}`);
}

async function applyAll() {
  if (!AutoState.results) return;
  const split = $("autoSplit").value;
  const overwrite = $("autoOverwrite").checked;
  // 批量直接写文件
  let count = 0;
  for (const name of Object.keys(AutoState.results)) {
    const newBoxes = AutoState.results[name];
    let boxesToSave;
    if (overwrite) {
      boxesToSave = newBoxes.map(b => [...b]);
    } else {
      // 读取已有再合并
      try {
        const existing = await getLabels(split, name);
        boxesToSave = [...(existing.boxes || []), ...newBoxes.map(b => [...b])];
      } catch (e) {
        boxesToSave = newBoxes.map(b => [...b]);
      }
    }
    await saveLabels(split, name, boxesToSave);
    if (boxesToSave.length > 0) State.labeled[split].add(name);
    else State.labeled[split].delete(name);
    AutoState.applied.add(name);
    count++;
  }
  // 刷新列表状态
  renderImageList();
  renderAutoResults();
  toast(`已应用 ${count} 张到 ${split}`);
  // 如果当前图片被覆盖，重载
  if (State.currentName && AutoState.results[State.currentName] !== undefined) {
    loadImage(State.currentName);
  }
}

function bindAutoEvents() {
  $("pickModelBtn").onclick = pickModel;
  $("inspectModelBtn").onclick = doInspect;
  $("autoRunBtn").onclick = doAutoRun;
  $("autoApplyBtn").onclick = () => {
    if (State.currentName && AutoState.results && AutoState.results[State.currentName]) {
      applyOne(State.currentName);
    } else {
      toast("当前图片无预测结果", true);
    }
  };
  $("autoApplyAllBtn").onclick = applyAll;
}

// 启动
init();
