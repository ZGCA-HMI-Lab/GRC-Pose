// Section reveals and navigation adapted from ZGCA HMI Lab’s 4LC page.
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "text") n.textContent = v; else n.setAttribute(k, v);
  }
  for (const k of kids) if (k) n.append(k);
  return n;
};
// Motion (crossfades, reveals, auto-advance) is left out when the system asks for less of it.
const RM = matchMedia("(prefers-reduced-motion: reduce)").matches;
if (!RM) {
  const rise = new IntersectionObserver((es) => {
    // Shown once in view, or once scrolled past (a fast scroll or a jump can skip the moment it enters).
    for (const e of es) if (e.isIntersecting || e.boundingClientRect.top < 0) { e.target.classList.add("in"); rise.unobserve(e.target); }
  }, { rootMargin: "0px 0px -8% 0px" });
  document.querySelectorAll("main section:not(#compare)").forEach((s) => { s.classList.add("rise"); rise.observe(s); });

  const hero = document.querySelector(".hero");
  let queued = false;
  const drift = () => { queued = false; hero.style.setProperty("--p", Math.min(1, Math.max(0, scrollY / (innerHeight * 0.7))).toFixed(3)); };
  addEventListener("scroll", () => { if (!queued) { queued = true; requestAnimationFrame(drift); } }, { passive: true });
  drift();
}

// Side rail: the parts are the nodes (large titles, grey until reached); their sections are
// listed underneath in small type. The line fills down to the current part.
(() => {
  const rail = document.querySelector(".rail");
  if (!rail) return;
  const fill = el("span", { class: "fill" });
  // Hidden sections (unfinished parts switched off in index.html) are left out of the rail.
  const parts = [...document.querySelectorAll("main > .part, main > section[data-nav]:not([hidden])")].map(node => {
    const secs = node.matches("section") ? [] : [...node.querySelectorAll(":scope > section[data-nav]:not([hidden])")];
    const first = secs[0] || node;
    const head = el("a", { class: "part-name", href: `#${first.id}` }, node.dataset.part || node.dataset.nav);
    const subs = secs.map(sec => ({ sec, a: el("a", { href: `#${sec.id}` }, sec.dataset.nav) }));
    const li = el("li", {}, head, ...(subs.length ? [el("div", { class: "subs" }, el("ul", {}, ...subs.map(x => el("li", {}, x.a))))] : []));
    return { node, head, subs, li };
  });
  const ol = el("ol", {}, fill, ...parts.map(p => p.li));
  // Back to the top of the page, sitting on the line's axis above the first part.
  const up = el("a", { class: "top", href: "#", "aria-label": "Back to top", title: "Back to top" });
  up.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 5h12M12 19V9m-5 5 5-5 5 5"/></svg>';
  up.addEventListener("click", (e) => { e.preventDefault(); scrollTo({ top: 0 }); history.replaceState(null, "", location.pathname + location.search); });
  rail.append(up, ol);
  const mid = a => a.getBoundingClientRect().top + a.offsetHeight / 2 - ol.getBoundingClientRect().top;

  let ticking = false;
  const update = () => {
    ticking = false;
    const line = innerHeight * 0.4, end = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
    let cur = -1;
    parts.forEach((p, i) => { if (p.node.getBoundingClientRect().top <= line) cur = i; });
    if (end) cur = parts.length - 1;
    if (cur !== last) { last = cur; follow(); }
    rail.classList.toggle("shown", cur >= 0);
    parts.forEach((p, i) => {
      p.li.classList.toggle("on", i === cur); p.li.classList.toggle("done", i < cur);
      let sub = -1;
      if (i === cur) p.subs.forEach((x, j) => { if (x.sec.getBoundingClientRect().top <= line) sub = j; });
      if (i === cur && end) sub = p.subs.length - 1;
      p.subs.forEach((x, j) => x.a.classList.toggle("on", j === Math.max(sub, 0) && i === cur));
    });
    place();
  };
  // Keep the line on the nodes while a part opens or closes.
  let last = -2, until = 0;
  const place = () => {
    const top = mid(parts[0].head);
    ol.style.setProperty("--top", `${top}px`);
    ol.style.setProperty("--span", `${mid(parts.at(-1).head) - top}px`);
    ol.style.setProperty("--fill", `${last >= 0 ? mid(parts[last].head) - top : 0}px`);
  };
  const follow = () => {
    const run = !until; until = performance.now() + 600;
    if (run) requestAnimationFrame(function step(t) { place(); if (t < until) requestAnimationFrame(step); else until = 0; });
  };
  addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
  addEventListener("resize", update);
  update();
})();

const qs = selector => document.querySelector(selector);
const wipe = qs('.wipe');
const source = qs('.wipe video');
const canvas = qs('.wipe canvas');
const ctx = canvas.getContext('2d');
const baseline = qs('#baseline');
const split = qs('#split');
const scrub = qs('#scrub');
const play = qs('#play');
const layout = qs('#layout');
const outside = qs('#outside');
// Inclusive frame ranges where a predicted mesh lies entirely outside the shared crop.
const offscreen = {
  'comparison/mug': {2: [[0, 200]], 3: [[0, 152]], 5: [[0, 8], [92, 132]]},
  'comparison/phone': {2: [[0, 155]], 3: [[3, 95]], 5: [[0, 155]]},
  'comparison/sugar': {3: [[157, 240]]}
};
let clip = 'comparison/mug';
let mediaTime = 0;
let userPaused = RM;

// Play a synchronized pair natively. Only the interactive wipe needs a canvas.
function draw() {
  if (source.readyState < 2) return;
  const paired = wipe.classList.contains('paired');
  if (!paired) {
    const w = source.videoWidth / 2, h = source.videoHeight;
    const left = Math.round(w * split.value / 100);
    if (left) ctx.drawImage(source, 0, 0, left, h, 0, 0, left, h);
    if (left < w) ctx.drawImage(source, w + left, 0, w - left, h, left, 0, w - left, h);
  }
  const frame = Math.round(mediaTime * 30);
  const ranges = offscreen[clip]?.[baseline.value] ?? [];
  outside.hidden = (!paired && split.value < 25) || !ranges.some(([a,b]) => frame >= a && frame <= b);
  if (Number.isFinite(source.duration)) scrub.value = mediaTime / source.duration * 1000;
}
let frameRequest;
function tick(now, metadata) {
  mediaTime = metadata?.mediaTime ?? source.currentTime;
  draw();
  if (!source.paused) {
    frameRequest = source.requestVideoFrameCallback ? source.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
  }
}
function stopDrawing() {
  if (frameRequest === undefined) return;
  if (source.cancelVideoFrameCallback) source.cancelVideoFrameCallback(frameRequest);
  else cancelAnimationFrame(frameRequest);
  frameRequest = undefined;
}
source.onloadeddata = source.onseeked = () => { mediaTime = source.currentTime; draw(); };
source.onplaying = () => { play.textContent = 'Pause'; stopDrawing(); tick(); };
source.onpause = () => { play.textContent = 'Play'; stopDrawing(); };
play.onclick = () => {
  userPaused = !source.paused;
  if (userPaused) source.pause();
  else source.play().catch(() => {});
};
function loadPair(time) {
  stopDrawing();
  outside.hidden = true;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  source.preload = 'auto';
  source.removeAttribute('poster');
  source.src = 'assets/videos/' + clip + '-' + baseline.value + '.mp4';
  source.onloadedmetadata = () => { if (time > 0) source.currentTime = time; };
  if (!userPaused) source.play().catch(() => {});
}
baseline.onchange = () => {
  qs('#left-label').textContent = baseline.selectedOptions[0].text.replace(' (tracking)', '');
  loadPair(source.currentTime);
};
layout.onclick = () => {
  const paired = wipe.classList.toggle('paired');
  layout.setAttribute('aria-pressed', String(!paired));
  split.hidden = paired;
  draw();
};
split.oninput = () => { wipe.style.setProperty('--split', split.value + '%'); draw(); };
scrub.oninput = () => {
  if (Number.isFinite(source.duration)) source.currentTime = source.duration * scrub.value / 1000;
};
document.querySelectorAll('.picker button').forEach(button => {
  button.onclick = () => {
    const video = button.closest('section').querySelector('video');
    for (const other of button.parentNode.children) other.setAttribute('aria-pressed', String(other === button));
    if (video === source) {
      if (clip === button.dataset.video) return;
      clip = button.dataset.video;
      scrub.value = 0;
      loadPair(0);
      return;
    } else {
      video.src = 'assets/videos/' + button.dataset.video + '.mp4';
      video.poster = 'assets/posters/' + button.dataset.poster + '.webp';
      video.setAttribute('aria-label',button.textContent);
    }
    video.play().catch(() => {});
  };
});
let autoStart;
const visible = new IntersectionObserver(entries => {
  for (const entry of entries) {
    const video = entry.target === wipe ? source : entry.target;
    if (video === source) clearTimeout(autoStart);
    if (entry.intersectionRatio < .2) video.pause();
    else if (video === source && !userPaused && !video.currentTime) {
      // Decode the opening frame while the section scrolls into place.
      source.preload = 'auto';
      autoStart = setTimeout(() => {
        if (!userPaused) source.play().catch(() => {});
      }, document.readyState === "complete" ? 250 : 1200);
    }
    else if ((video === source ? !userPaused : !RM) && video.muted) video.play().catch(() => {});
    else if (video === source && video.readyState === 0) { video.preload = 'auto'; video.load(); }
  }
}, {threshold: [.2]});
document.querySelectorAll('section > video, .wipe').forEach(node => visible.observe(node));
qs('.copy').onclick = async function () {
  const code = qs('pre code');
  try {
    await navigator.clipboard.writeText(code.textContent);
    this.textContent = 'Copied';
  } catch {
    getSelection().selectAllChildren(code);
    this.textContent = 'Selected';
  }
  setTimeout(() => { this.textContent = 'Copy'; }, 1800);
};
