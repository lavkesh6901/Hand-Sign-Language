const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const resultEl = document.getElementById('result');
const iconEl = document.getElementById('gesture-icon');
const confidenceBar = document.getElementById('confidence-bar');

const voiceSelect = document.getElementById('voiceSelect');
const volumeSlider = document.getElementById('volume');
const pitchSlider = document.getElementById('pitch');
const rateSlider = document.getElementById('rate');
const statsEl = document.getElementById('stats');

let predictionCounts = {};
let fps = 0;
let lastTime = performance.now();
let lastSpoken = "";

navigator.mediaDevices.getUserMedia({ video: true }).then(stream => {
  video.srcObject = stream;
  video.play();

  video.addEventListener('loadeddata', () => {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    loadVoices();

    setInterval(() => {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(blob => {
        const formData = new FormData();
        formData.append('image', blob, 'frame.jpg');

        fetch("http://localhost:5000/predict", {
          method: "POST",
          body: formData
        })
        .then(res => res.json())
        .then(data => {
          const label = data.prediction;
          const confidence = data.confidence;

          updatePrediction(label, confidence);
          if (label !== lastSpoken && label !== "No hand detected") {
            lastSpoken = label;
            speak(label);
          }
        })
        .catch(err => console.error("Prediction error:", err));

        const now = performance.now();
        fps = Math.round(1000 / (now - lastTime));
        lastTime = now;
      }, 'image/jpeg');
    }, 1000);
  });
});

// 🔊 Text-to-Speech
function speak(text) {
  if (!speechSynthesis) return;
  const utter = new SpeechSynthesisUtterance(text);
  utter.voice = speechSynthesis.getVoices().find(v => v.name === voiceSelect.value);
  utter.volume = parseFloat(volumeSlider.value);
  utter.pitch = parseFloat(pitchSlider.value);
  utter.rate = parseFloat(rateSlider.value);
  speechSynthesis.cancel();
  speechSynthesis.speak(utter);
}

// 📊 Prediction & UI
function updatePrediction(label, confidence) {
  resultEl.textContent = label;

  const icons = {
    Bad: "👎",
    For: "➡️",
    Good: "👍",
    Hello: "👋",
    Help: "🆘",
    Like: "❤️",
    Me: "👈",
    No: "✋",
    Okay: "👌",
    Thanks: "🙏",
    Worry: "😟",
    Yes: "✅",
    You: "👉",
    
  };
  iconEl.textContent = icons[label] || "❓";

  confidenceBar.style.width = (confidence * 100).toFixed(1) + "%";
  confidenceBar.style.backgroundColor =
    confidence > 0.8 ? "green" :
    confidence > 0.5 ? "orange" : "red";

  if (!predictionCounts[label]) predictionCounts[label] = 0;
  predictionCounts[label]++;

  let statsText = `<strong>📈 Stats</strong><br>`;
  for (let [label, count] of Object.entries(predictionCounts)) {
    statsText += `${label}: ${count}<br>`;
  }
  statsText += `FPS: ${fps}`;
  statsEl.innerHTML = statsText;
}

// 🔁 Load Voices
function loadVoices() {
  const voices = speechSynthesis.getVoices();
  voiceSelect.innerHTML = '';
  voices.forEach(voice => {
    const option = document.createElement("option");
    option.value = voice.name;
    option.textContent = `${voice.name} (${voice.lang})`;
    voiceSelect.appendChild(option);
  });
}
if (typeof speechSynthesis !== "undefined") {
  speechSynthesis.onvoiceschanged = loadVoices;
}
