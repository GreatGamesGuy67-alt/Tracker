 let soundEnabled = true;
    let audioCtx = null;

    function toggleSound() {
      soundEnabled = !soundEnabled;
      document.getElementById("sound-btn").textContent = soundEnabled ? "🔊 SFX: ON" : "🔇 SFX: OFF";
    }

    function playTone(freq, type = "sine", duration = 0.12) {
      if (!soundEnabled) return;
      try {
        if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = type;
        osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
        gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start();
        osc.stop(audioCtx.currentTime + duration);
      } catch (e) {}
    }

    const roastSets = [
      [
        { target: "Target: Dad", status: "NOT FOUND", title: "Dad not found.", reason: "Reason: Left for milk (Estimated arrival: Never).", type: "danger" },
        { target: "Target: Rizz", status: "ERROR -∞", title: "Tracking Rizz: Error -∞", reason: "Critical failure. Zero game detected within a 50-mile radius.", type: "danger" },
        { target: "Target: Girlfriend", status: "ERROR 404", title: "Girlfriend: 404 Not Found", reason: "Did you mean: 'Imaginary Friend' or 'AI Chatbot'?", type: "danger" },
        { target: "Target: Bank Account", status: "CRITICAL", title: "Balance: $0.43", reason: "Warning: Put the iced coffee down and get a job.", type: "warn" },
        { target: "Target: Touching Grass", status: "OVERDUE", title: "Grass Contact: 0%", reason: "Last outdoor interaction recorded 412 days ago.", type: "warn" },
        { target: "Target: Brain Cells", status: "1 ACTIVE", title: "Single Cell Detected", reason: "Currently bouncing around your skull like a DVD screensaver.", type: "danger" }
      ],
      [
        { target: "Target: Dad", status: "STILL GONE", title: "Dad not found.", reason: "Update: The grocery store line is apparently 15 years long.", type: "danger" },
        { target: "Target: Rizz", status: "UNDERFLOW", title: "Tracking Rizz: Error -∞", reason: "Even your reflection leaves you on read.", type: "danger" },
        { target: "Target: Girlfriend", status: "ERROR 404", title: "Girlfriend: 404 Not Found", reason: "Server timed out waiting for someone to lower their standards.", type: "danger" },
        { target: "Target: Sleep Schedule", status: "CORRUPTED", title: "Status: Nocturnal Gremlin", reason: "Going to bed at 4:30 AM is not a personality trait.", type: "warn" },
        { target: "Target: Screen Time", status: "16 HRS/DAY", title: "Thumb Muscle: Elite", reason: "You have scrolled the equivalent of Mount Everest today.", type: "warn" },
        { target: "Target: Aura", status: "-10,000", title: "Aura Debt Detected", reason: "Tripped over flat ground in public. Recovery unlikely.", type: "danger" }
      ],
      [
        { target: "Target: Dad", status: "OFF-GRID", title: "Dad not found.", reason: "Reason: Switched to oat milk in another hemisphere.", type: "danger" },
        { target: "Target: Rizz", status: "NEGATIVE", title: "Tracking Rizz: Error -∞", reason: "You say 'You too' when the waiter says 'Enjoy your meal.'", type: "danger" },
        { target: "Target: Girlfriend", status: "ERROR 404", title: "Girlfriend: 404 Not Found", reason: "Even Tinder asked if you wanted to switch to single-player mode.", type: "danger" },
        { target: "Target: Posture", status: "SHRIMP", title: "Spine Shape: Question Mark", reason: "Sitting like a folded lawn chair in front of your screen.", type: "warn" },
        { target: "Target: Hairline", status: "RETREATING", title: "Tactical Retreat Detected", reason: "Forehead is slowly gaining territory every fiscal quarter.", type: "warn" },
        { target: "Target: Group Chat", status: "MUTED", title: "Status: Ignored", reason: "Your last 4 memes received zero reactions.", type: "info" }
      ]
    ];

    const meterConfigs = [
      { label: "Rizz Capacity", val: "0.00%", width: "2%", color: "var(--danger)" },
      { label: "Copium Reserves", val: "99.8%", width: "99%", color: "var(--warn)" },
      { label: "Chance of Text Back", val: "0.01%", width: "3%", color: "var(--danger)" },
      { label: "Screen Addiction", val: "100%", width: "100%", color: "var(--accent)" }
    ];

    const customRoastTemplates = [
      (t) => ({ status: "ERROR 404", title: `${t}: Not Found`, reason: `Satellite scanned 8 billion humans. "${t}" wants nothing to do with you.` }),
      (t) => ({ status: "OUT OF RANGE", title: `${t}: Fled the Country`, reason: `The moment "${t}" detected your location, they booked a one-way flight.` }),
      (t) => ({ status: "CRITICAL LOW", title: `${t}: 0.00% Detected`, reason: `Even NASA's James Webb Telescope couldn't locate "${t}" in your life.` }),
      (t) => ({ status: "BLOCKED", title: `${t}: Restraining Order Active`, reason: `System firewall prevented tracking "${t}" for their own safety.` })
    ];

    let setIndex = 0;

    function startTracking() {
      playTone(520, "square", 0.1);
      const log = document.getElementById("status-log");
      const btn = document.getElementById("start-btn");
      btn.disabled = true;
      btn.textContent = "TRIANGULATING...";
      log.textContent = "Requesting satellite GPS coordinates...";

      if ("geolocation" in navigator) {
        navigator.geolocation.getCurrentPosition(
          (pos) => {
            const lat = pos.coords.latitude.toFixed(4);
            const lon = pos.coords.longitude.toFixed(4);
            const acc = Math.round(pos.coords.accuracy);
            runFakeScan(`LOCKED: ${lat}° N, ${lon}° W (±${acc}m) — Target confirmed sitting alone in their room.`);
          },
          () => {
            runFakeScan("LOCATION BLOCKED — Cowardice detected. Triangulating via your terrible Wi-Fi instead...");
          },
          { timeout: 6000 }
        );
      } else {
        runFakeScan("GPS UNAVAILABLE — Scanning local disappointment levels...");
      }
    }

    function runFakeScan(coordMessage) {
      const log = document.getElementById("status-log");
      const coordsBar = document.getElementById("coords-bar");
      const steps = [
        "Bypassing FBI firewall...",
        "Scanning local grocery stores for Dad...",
        "Measuring rizz levels (using electron microscope)...",
        "Searching relationship database (0 rows returned)..."
      ];

      let i = 0;
      const interval = setInterval(() => {
        if (i < steps.length) {
          playTone(440 + i * 90, "sine", 0.08);
          log.textContent = steps[i];
          i++;
        } else {
          clearInterval(interval);
          playTone(180, "sawtooth", 0.3);
          log.textContent = "SCAN COMPLETE. BRUTAL REALITY LOADED BELOW.";
          coordsBar.style.display = "block";
          coordsBar.textContent = coordMessage;
          document.getElementById("start-btn").style.display = "none";
          document.getElementById("dashboard").style.display = "flex";
          renderRoasts();
          renderMeters();
          startTerminalFeed();
        }
      }, 600);
    }

    function renderRoasts() {
      playTone(300, "triangle", 0.15);
      const grid = document.getElementById("results-grid");
      grid.innerHTML = "";

      const currentRoasts = roastSets[setIndex % roastSets.length];
      setIndex++;

      currentRoasts.forEach((item, idx) => {
        const card = document.createElement("div");
        card.className = `card ${item.type !== "danger" ? item.type : ""}`;
        card.style.animationDelay = `${idx * 0.08}s`;
        card.innerHTML = `
          <div>
            <div class="card-header">
              <span>${item.target}</span>
              <span class="status-pill">${item.status}</span>
            </div>
            <h3>${item.title}</h3>
          </div>
          <p>${item.reason}</p>
        `;
        grid.appendChild(card);
      });
    }

    function renderMeters() {
      const container = document.getElementById("meters-container");
      container.innerHTML = meterConfigs.map(m => `
        <div class="meter-item">
          <div class="meter-label">
            <span>${m.label}</span>
            <span style="color: ${m.color}; font-weight: bold;">${m.val}</span>
          </div>
          <div class="meter-track">
            <div class="meter-fill" style="width: ${m.width}; background: ${m.color};"></div>
          </div>
        </div>
      `).join("");
    }

    function scanCustomTarget() {
      const input = document.getElementById("custom-input");
      const raw = input.value.trim();
      if (!raw) return;

      playTone(220, "sawtooth", 0.2);
      const template = customRoastTemplates[Math.floor(Math.random() * customRoastTemplates.length)];
      const res = template(raw);

      const box = document.getElementById("custom-result");
      box.style.display = "block";
      box.innerHTML = `
        <div class="card" style="opacity: 1; margin-top: 0.5rem;">
          <div class="card-header">
            <span>Custom Target: ${escapeHtml(raw)}</span>
            <span class="status-pill">${res.status}</span>
          </div>
          <h3>${escapeHtml(res.title)}</h3>
          <p>${escapeHtml(res.reason)}</p>
        </div>
      `;
    }

    function escapeHtml(str) {
      const div = document.createElement("div");
      div.textContent = str;
      return div.innerHTML;
    }

    function startTerminalFeed() {
      const term = document.getElementById("terminal-log");
      const logs = [
        { cls: "", txt: "[OK] Satellite link established." },
        { cls: "err", txt: "[ERR] Dad.exe stopped responding in Dairy Aisle 4." },
        { cls: "err", txt: "[ERR] Rizz overflow: Value dropped below -Infinity." },
        { cls: "wrn", txt: "[WARN] Browser history flagged as 'Down Bad'." },
        { cls: "err", txt: "[404] Girlfriend packet lost in transmission." },
        { cls: "wrn", txt: "[WARN] User hasn't drank water in 14 hours." },
        { cls: "", txt: "[INFO] Listening for incoming texts... (0 received)" }
      ];

      term.innerHTML = "";
      let idx = 0;
      const timer = setInterval(() => {
        if (idx < logs.length) {
          const line = document.createElement("div");
          line.className = logs[idx].cls;
          line.textContent = `> ${new Date().toLocaleTimeString()} ${logs[idx].txt}`;
          term.appendChild(line);
          term.scrollTop = term.scrollHeight;
          idx++;
        } else {
          clearInterval(timer);
        }
      }, 900);
    }

    function copyReport() {
      const summary = [
        "📡 TRACKER SURVEILLANCE REPORT:",
        "❌ Dad: Not found (Left for milk)",
        "❌ Rizz: Error -∞",
        "❌ Girlfriend: 404 Not Found",
        "⚠️ Copium Level: 99.8%",
        "Scan yourself if you dare!"
      ].join("\n");

      const textarea = document.createElement("textarea");
      textarea.value = summary;
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      document.body.removeChild(textarea);

      const toast = document.getElementById("toast");
      toast.classList.add("show");
      setTimeout(() => toast.classList.remove("show"), 2500);
    }
