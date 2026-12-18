/* Lucian UX/UI Prompt #416 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#416 */

(function () {
  var root = document.querySelector(".u416");
  var tl = root.querySelector('.u416-tl'), th = root.querySelector('.u416-th');
  var tabs = Array.prototype.slice.call(root.querySelectorAll('.u416-tab'));
  var pns = Array.prototype.slice.call(root.querySelectorAll('.u416-pn'));
  var uid = 'u416-' + Math.random().toString(36).slice(2, 7);
  var cur = 0;
  tabs.forEach(function (t, i) { t.id = uid + '-t' + i; pns[i].id = uid + '-p' + i; t.setAttribute('aria-controls', pns[i].id); pns[i].setAttribute('aria-labelledby', t.id); });
  function thumb(i, dir) {
    var t = tabs[i], W = tl.clientWidth;
    th.style.setProperty('--tl', dir > 0 ? '.62s' : '.38s');
    th.style.setProperty('--tr', dir > 0 ? '.38s' : '.62s');
    th.style.setProperty('--l', t.offsetLeft + 'px');
    th.style.setProperty('--r', (W - t.offsetLeft - t.offsetWidth) + 'px');
  }
  function select(i, focus) {
    if (i === cur) { if (focus) tabs[i].focus({ preventScroll: true }); return; }
    var d = i > cur ? 1 : -1, old = pns[cur], nw = pns[i];
    old.style.setProperty('--d', -d); old.classList.remove('is-on');
    nw.style.transition = 'none'; nw.style.setProperty('--d', d); void nw.offsetWidth; nw.style.transition = '';
    nw.classList.add('is-on');
    tabs.forEach(function (t, k) { t.setAttribute('aria-selected', String(k === i)); t.tabIndex = k === i ? 0 : -1; });
    thumb(i, d);
    old.inert = true; nw.inert = false;
    cur = i;
    root.dispatchEvent(new CustomEvent("sourcechange", {detail: i}));
    if (focus) tabs[i].focus({ preventScroll: true });
  }
  tabs.forEach(function (t, i) { t.addEventListener('click', function () { select(i); }); });
  tl.addEventListener('keydown', function (e) {
    var n = tabs.length, to = e.key === 'ArrowRight' ? cur + 1 : e.key === 'ArrowLeft' ? cur - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? n - 1 : null;
    if (to === null) return;
    e.preventDefault(); select((to + n) % n, true);
  });
  th.style.transition = 'none'; thumb(0, 1); void th.offsetWidth; th.style.transition = '';
})();

(() => {
  const get = name => document.getElementById("behavior-" + name);
  const view = get("view"), canvas = get("frame"), ctx = canvas.getContext("2d");
  const play = get("play"), seek = get("seek"), status = get("status");
  const file = get("file"), showBoxes = get("boxes");
  const labels = ["lying", "standing", "moving", "eating", "drinking", "exploring"];
  const colors = ["#78dafa", "#f7b1ed", "#ff9876", "#81e4aa", "#ffda68", "#b9acff"];
  const counters = labels.map((label, index) => {
    const row = document.createElement("div");
    const name = document.createElement("dt"), count = document.createElement("dd");
    name.style.setProperty("--swatch", colors[index]);
    name.lang = "en";
    name.textContent = label;
    row.append(name, count);
    get("counts").append(row);
    return count;
  });

  let source, timer, playing = false;
  // The same frozen frame is used for inference and display, even on a slow CPU.
  const snapshot = document.createElement("canvas");
  let boxes = null;

  function render() {
    counters.forEach((node, i) => {
      node.textContent = boxes ? boxes.filter(b => b[0] === i).length : "–";
    });
    if (!boxes) {
      canvas.setAttribute("aria-label", status.textContent || "Khung hình dự đoán hành vi");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    const scale = Math.min(canvas.width / snapshot.width, canvas.height / snapshot.height);
    const w = snapshot.width * scale, h = snapshot.height * scale;
    const left = (canvas.width - w) / 2, top = (canvas.height - h) / 2;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(snapshot, left, top, w, h);
    const totals = counters.map((n, i) => Number(n.textContent) ? n.textContent + " " + labels[i] : "").filter(Boolean);
    canvas.setAttribute("aria-label", totals.join(", ") || "Không có dự đoán trên ngưỡng");
    if (!showBoxes.checked) return;

    const compact = canvas.clientWidth < 520;
    const size = compact ? 30 : 22;
    ctx.font = 'bold ' + size + 'px "Bricolage Grotesque", sans-serif';
    ctx.textBaseline = "middle";
    const tags = [];
    for (const [id, confidence, x1, y1, x2, y2] of boxes) {
      const x = left + x1*w, y = top + y1*h;
      const width = (x2-x1)*w, height = (y2-y1)*h;
      ctx.lineWidth = 6;
      ctx.strokeStyle = "#1119";
      ctx.strokeRect(x, y, width, height);
      ctx.lineWidth = 4;
      ctx.strokeStyle = colors[id];
      ctx.strokeRect(x, y, width, height);

      const text = labels[id] + " " + confidence.toFixed(2);
      const tw = Math.ceil(ctx.measureText(text).width) + 18, th = size + 12;
      const tx = Math.max(0, Math.min(x, canvas.width - tw));
      // Try both ends of the box before stacking labels inside a crowded pen.
      const positions = [y-th, y+height, y, y+height-th, y+th, y+2*th, y+3*th];
      const ty = positions.find(p => p >= 0 && p+th <= canvas.height &&
        tags.every(t => p+th <= t.y || p >= t.y+th || tx+tw <= t.x || tx >= t.x+t.width));
      tags.push({x: tx, y: ty ?? Math.max(0, y-th), width: tw, color: colors[id], text});
    }
    for (const tag of tags) {
      ctx.fillStyle = tag.color;
      ctx.fillRect(tag.x, tag.y, tag.width, size+12);
      ctx.fillStyle = "#10231e";
      ctx.fillText(tag.text, tag.x+9, tag.y+(size+12)/2);
    }
  }

  function setPlaying(value) {
    clearTimeout(timer);
    playing = value;
    play.textContent = value ? "Dừng" : "Phát";
    if (value) document.getElementById("demo-video").pause();
  }

  function fail(message) {
    setPlaying(false);
    status.textContent = message;
    play.disabled = seek.disabled = true;
    boxes = null;
    render();
  }

  async function predict(frame) {
    const body = await new Promise(resolve => frame.toBlob(resolve, "image/jpeg", .96));
    const response = await fetch("/api/behavior", {method: "POST", body});
    if (!response.headers.get("content-type")?.includes("application/json")) {
      throw new Error("Hãy mở demo bằng python3 demo/serve.py để thử tệp riêng.");
    }
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    return result.boxes;
  }

  function advance() {
    const next = Number(seek.value) + 1;
    if (next > Number(seek.max)) setPlaying(false);
    else seekFrame(next);
  }

  function seekFrame(index) {
    clearTimeout(timer);
    seek.value = index;
    source.version++;
    source.media.currentTime = index / source.fps;
  }

  async function drawFrame(item) {
    if (item !== source) return;
    const {media, sample, version, fps} = item;
    const start = performance.now();
    const index = Number(seek.value);
    const width = media.videoWidth || media.naturalWidth;
    const height = media.videoHeight || media.naturalHeight;
    const factor = Math.min(1, 1920 / Math.max(width, height));
    const frame = document.createElement("canvas");
    frame.width = Math.max(1, Math.round(width*factor));
    frame.height = Math.max(1, Math.round(height*factor));
    frame.getContext("2d").drawImage(media, 0, 0, frame.width, frame.height);
    try {
      const predictions = sample ? sample.frames[index] : await predict(frame);
      if (item !== source || item.version !== version) return;
      snapshot.width = frame.width;
      snapshot.height = frame.height;
      snapshot.getContext("2d").drawImage(frame, 0, 0);
      boxes = predictions;
      status.textContent = "";
      render();
      const seconds = Math.floor(index / fps);
      get("time").textContent = [Math.floor(seconds/60), seconds%60].map(n => String(n).padStart(2,"0")).join(":");
      if (item.video) {
        play.disabled = seek.disabled = false;
        seek.setAttribute("aria-valuetext", (index/fps).toFixed(1) + " giây");
        if (playing) timer = setTimeout(advance, Math.max(0, 1000/fps - (performance.now()-start)));
      }
    } catch (error) {
      if (item === source && item.version === version) fail(error.message || "Không thể kết nối với localhost.");
    }
  }

  function openSource(sample, upload) {
    setPlaying(false);
    if (source?.url) URL.revokeObjectURL(source.url);
    play.disabled = seek.disabled = true;
    get("name").textContent = upload?.name || "Ảnh hoặc video";
    const isVideo = Boolean(sample || upload?.type.startsWith("video/"));
    play.hidden = seek.hidden = get("time").hidden = !isVideo;
    seek.step = 1;
    seek.value = 0;
    seek.removeAttribute("aria-valuetext");
    get("time").textContent = "00:00";
    boxes = null;
    render();
    source = null;
    if (!sample && !upload) {
      status.textContent = "Chọn ảnh hoặc video để dự đoán hành vi.";
      return;
    }
    const media = isVideo ? document.createElement("video") : new Image();
    const item = source = {sample, media, video: isVideo, fps: sample?.fps || 4, version: 0};
    status.textContent = sample ? "Đang mở đoạn mẫu…" : "Đang phân tích trên máy…";
    media.onerror = () => {
      if (item === source) fail("Không đọc được tệp. Hãy chọn ảnh hoặc video khác.");
    };
    if (isVideo) {
      media.muted = media.playsInline = true;
      media.preload = "auto";
      media.onloadeddata = () => {
        if (item !== source) return;
        if (!Number.isFinite(media.duration)) return fail("Không xác định được thời lượng video.");
        seek.max = sample ? sample.frames.length-1 : Math.max(0, Math.ceil(media.duration*item.fps)-1);
        drawFrame(item);
      };
      media.onseeked = () => drawFrame(item);
    } else {
      media.onload = () => drawFrame(item);
    }
    media.src = sample?.src || (item.url = URL.createObjectURL(upload));
  }

  document.querySelector(".u416").addEventListener("sourcechange", event => {
    file.value = "";
    openSource(behaviorSamples[event.detail]);
  });
  file.addEventListener("change", () => openSource(null, file.files[0]));
  play.addEventListener("click", () => {
    setPlaying(!playing);
    if (!playing) return;
    if (seek.value === seek.max) seekFrame(0);
    else advance();
  });
  document.getElementById("demo-video").addEventListener("play", () => setPlaying(false));
  seek.addEventListener("input", () => {
    setPlaying(false);
    source.version++;
  });
  seek.addEventListener("change", () => seekFrame(Number(seek.value)));
  showBoxes.addEventListener("change", render);
  get("full").hidden = !document.fullscreenEnabled;
  get("full").addEventListener("click", () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else view.requestFullscreen();
  });
  new ResizeObserver(render).observe(canvas);
  document.fonts.ready.then(render);
  openSource(behaviorSamples[0]);
})();
