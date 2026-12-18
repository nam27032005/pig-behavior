/* Lucian UX/UI Prompt #195 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#195 */
(() => {
  const video = document.getElementById("demo-video");
  const root = video?.closest(".ux.u195");
  if (!root) return;

  const chapters = [...root.querySelectorAll(".chapters button[data-ch]")];
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let pendingTime = null;
  let pulse;

  function updateChapter() {
    const time = pendingTime ?? video.currentTime;
    let active = null;
    for (const chapter of chapters) {
      if (Number(chapter.dataset.time) <= time) active = chapter;
    }
    for (const chapter of chapters) {
      chapter.setAttribute("aria-pressed", String(chapter === active));
    }
    root.dataset.state = active ? `chapter-${active.dataset.ch}` : "initial";
  }

  function seekToChapter() {
    if (pendingTime === null || !video.readyState) return;
    video.currentTime = pendingTime;
    pendingTime = null;
  }

  for (const chapter of chapters) {
    chapter.addEventListener("click", () => {
      pendingTime = Number(chapter.dataset.time);
      seekToChapter();
      updateChapter();
      if (!motion.matches && video.animate) {
        pulse?.cancel();
        pulse = video.animate(
          [{ transform: "scale(1.07)", opacity: .5 }, { transform: "scale(1)", opacity: 1 }],
          { duration: 600, easing: "cubic-bezier(.2,.8,.2,1)" },
        );
      }
    });
  }

  video.addEventListener("loadedmetadata", () => {
    seekToChapter();
    updateChapter();
  });
  video.addEventListener("timeupdate", updateChapter);
  video.addEventListener("seeking", updateChapter);
  updateChapter();
})();
