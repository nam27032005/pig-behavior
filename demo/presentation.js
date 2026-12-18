"use strict";

const video = document.querySelector("#demo-video");
const videoStatus = document.querySelector("#video-status");
const chapters = [...document.querySelectorAll(".chapters button")];

video.addEventListener("error", () => {
  videoStatus.hidden = false;
});

document.querySelector("#watch").addEventListener("click", (event) => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  video.play().catch(() => {
    if (video.error) videoStatus.hidden = false;
  });
});

for (const link of document.querySelectorAll("[data-chapter]")) {
  link.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    chapters[Number(link.dataset.chapter)].click();
  });
}
