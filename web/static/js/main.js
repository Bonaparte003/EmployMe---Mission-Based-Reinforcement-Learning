import { createScene } from "./scene.js";
import { createUI } from "./ui.js";

const canvas = document.getElementById("scene");
const chip = document.getElementById("status-chip");

function showError(err) {
  console.error(err);
  if (chip) {
    chip.textContent = "Scene error — check console";
  }
  const wrap = document.querySelector(".stage-wrap");
  if (wrap && !wrap.querySelector(".scene-error")) {
    const note = document.createElement("div");
    note.className = "scene-error";
    note.style.cssText =
      "position:absolute;inset:24px;display:flex;align-items:center;justify-content:center;color:#788496;font-weight:700;text-align:center;padding:24px;";
    note.textContent =
      "Three.js scene failed to load. Check the browser console (CDN / network).";
    wrap.appendChild(note);
  }
}

let scene;
let ui;
try {
  scene = createScene(canvas);
  ui = createUI();
} catch (err) {
  showError(err);
}

function connect() {
  if (!ui || !scene) return;
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${protocol}://${location.host}/ws`);

  ws.addEventListener("open", () => {
    chip.textContent = "Connected";
    if (ui && typeof ui.setControlSender === "function") {
      ui.setControlSender((action) => {
        ws.send(
          JSON.stringify({
            type: "control",
            payload: { action },
          }),
        );
      });
    }
  });

  ws.addEventListener("message", (event) => {
    try {
      const message = JSON.parse(event.data);
      if (message.type === "state" || message.type === "done") {
        const state = message.payload;
        state.done = message.type === "done";
        ui.update(state);
        scene.setState(state);
      }
    } catch (err) {
      showError(err);
    }
  });

  ws.addEventListener("close", () => {
    chip.textContent = "Reconnecting…";
    setTimeout(connect, 1200);
  });

  ws.addEventListener("error", () => {
    chip.textContent = "Socket error";
  });
}

connect();
